import sys
import tempfile
import unittest
import os
from io import StringIO
from pathlib import Path
from unittest.mock import AsyncMock, patch

from citrus_code.agent.events import AgentStartEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, TextContent, ToolCall, ToolResultMessage, UserMessage
from citrus_code.cli.render import Console
from citrus_code.cli.main import parse_options, run_application
from citrus_code.cli.session_files import recent_sessions
from citrus_code.cli.terminal import InteractiveTerminal, ResumeRequest
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.session.recovery import recover_interrupted_task


class SessionPickerTest(unittest.IsolatedAsyncioTestCase):
    async def test_old_resume_prompt_is_hidden_only_at_resume_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "old.jsonl"
            old = SessionManager.create(root, path)
            text = ("请继续上次中断的任务。先检查当前工作区和已有工具结果；"
                    "对于执行状态未知的工具调用，先核实实际状态，再决定如何继续。")
            old.append_message(UserMessage(content="原始问题", timestamp=1), task_start=True)
            old.append_runtime("task_end", reason="interrupted")
            old.append_message(UserMessage(content=text, timestamp=2))
            old.append_message(UserMessage(content="用户补充", timestamp=3))
            old.append_runtime("task_end", reason="aborted")
            provider = FakeProvider(["完成"], delay_seconds=0)
            old.append_model_change(provider.id, provider.get_models()[0].id)
            original = path.read_bytes()
            restored = SessionManager.load(path)
            session = CodingSession(provider, provider.get_models()[0], [], restored, auto_compact=False)
            self.assertEqual([m.content for m in session.agent.state.messages], ["原始问题", "用户补充"])
            console = Console()
            console.rich.file = StringIO()
            console.restore_last_turn(session)
            self.assertNotIn("请继续上次", console.rich.file.getvalue())
            self.assertIn("用户补充", console.rich.file.getvalue())
            self.assertEqual(path.read_bytes(), original)
            restored.append_message(UserMessage(content=text, timestamp=4), task_start=True)
            self.assertEqual(restored.build_context().messages[-1].content, text)

    async def test_sessions_then_continue_after_manual_stop_keeps_tool_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = SessionManager.create(root, root / "old.jsonl")
            old.append_message(UserMessage(content="检查 issue", timestamp=1), task_start=True)
            for call_id, output, failed in [("a", "gh unavailable", True), ("b", "22 issues", False)]:
                call = ToolCall(id=call_id, name="powershell", arguments={"command": "query"})
                old.append_message(AssistantMessage(
                    content=[call], api="fake", provider="fake", model="fake-text",
                    usage=None, stop_reason="toolUse", timestamp=2,
                ))
                old.append_runtime("tool_intent", call_id=call_id)
                old.append_message(ToolResultMessage(tool_call_id=call_id, tool_name=call.name,
                                   content=[TextContent(text=output)], is_error=failed, timestamp=3))
            old.append_runtime("task_end", reason="aborted")
            current = SessionManager.create(root, root / "current.jsonl")
            provider = FakeProvider(["检查完成"], delay_seconds=0)
            model = provider.get_models()[0]
            console = Console()
            console.rich.file = StringIO()
            picker = InteractiveTerminal(CodingSession(provider, model, [], current, auto_compact=False), console)
            self.assertTrue(await picker._command("/sessions"))
            self.assertEqual(picker._resume_request, ResumeRequest(old.file_path))
            restored = SessionManager.load(old.file_path)
            self.assertFalse(recover_interrupted_task(restored))
            session = CodingSession(provider, model, [], restored, auto_compact=False)
            console.restore_last_turn(session)
            self.assertIn("gh unavailable", console.rich.file.getvalue())
            self.assertIn("22 issues", console.rich.file.getvalue())
            self.assertEqual(restored.current_task(), ("检查 issue", "aborted"))
            terminal = InteractiveTerminal(session, console)
            before = restored.build_context().messages
            console.rich.file = StringIO()
            with patch.object(provider, "stream", wraps=provider.stream) as stream:
                await terminal._command("/continue")
                self.assertEqual((await terminal._active).exit_code, 0)
                self.assertEqual(stream.call_args.kwargs["context"].messages, before)
            self.assertNotIn("请继续上次", console.rich.file.getvalue())
            self.assertNotIn("你 ", console.rich.file.getvalue())
            self.assertEqual(restored.build_context().messages[:-1], before)
            self.assertEqual(sum(getattr(e, "kind", None) == "task_resume" for e in restored.get_branch()), 1)
            self.assertEqual(restored.current_task(), ("检查 issue", "stop"))
            results = [m for m in restored.build_context().messages if isinstance(m, ToolResultMessage)]
            self.assertEqual([(m.tool_call_id, m.is_error) for m in results], [("a", True), ("b", False)])

    async def test_abort_then_direct_continue_and_second_interruption(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = SessionManager.create(root, root / "old.jsonl")
            provider = FakeProvider(["完成"], delay_seconds=0)
            model = provider.get_models()[0]
            session = CodingSession(provider, model, [], old, auto_compact=False)
            async for event in session.prompt("原任务"):
                if isinstance(event, AgentStartEvent):
                    session.abort()
            self.assertEqual(old.current_task(), ("原任务", "aborted"))
            current = SessionManager.create(root, root / "current.jsonl")
            console = Console()
            console.rich.file = StringIO()
            picker = InteractiveTerminal(CodingSession(provider, model, [], current, auto_compact=False), console)
            self.assertTrue(await picker._command("/continue"))
            self.assertEqual(picker._resume_request, ResumeRequest(old.file_path, continue_task=True))
            restored = SessionManager.load(old.file_path)
            resumed = CodingSession(provider, model, [], restored, auto_compact=False)
            stream = resumed.prompt(continuation=True)
            self.assertIsInstance(await stream.__anext__(), AgentStartEvent)
            await stream.aclose()
            again = SessionManager.load(old.file_path)
            self.assertEqual(again.current_task(), ("原任务", "running"))
            self.assertEqual(again.build_context().messages, old.build_context().messages)
            self.assertTrue(recover_interrupted_task(again))
            terminal = InteractiveTerminal(CodingSession(provider, model, [], again, auto_compact=False), console)
            await terminal._continue_restored_task()
            self.assertEqual((await terminal._active).exit_code, 0)
            self.assertEqual(again.current_task(), ("原任务", "stop"))
            self.assertEqual([m.content for m in again.build_context().messages if isinstance(m, UserMessage)], ["原任务"])

    async def test_completed_turn_does_not_switch_to_an_older_aborted_session(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = SessionManager.create(root, root / "old.jsonl")
            old.append_message(UserMessage(content="旧任务", timestamp=1), task_start=True)
            old.append_runtime("task_end", reason="aborted")
            current = SessionManager.create(root, root / "current.jsonl")
            current.append_message(UserMessage(content="已完成", timestamp=2), task_start=True)
            current.append_runtime("task_end", reason="stop")
            provider = FakeProvider([], delay_seconds=0)
            terminal = InteractiveTerminal(CodingSession(provider, provider.get_models()[0], [], current,
                                                          auto_compact=False), Console())
            self.assertFalse(await terminal._command("/continue"))
            self.assertIsNone(terminal._resume_request)
            self.assertIsNone(terminal._active)

    async def test_picker_and_continue_use_selected_session_history(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old_path = root / "old.jsonl"
            old = SessionManager.create(root, old_path)
            old.append_message(UserMessage(content="完成测试任务", timestamp=1), task_start=True)
            old.append_runtime("task_end", reason="interrupted")
            current = SessionManager.create(root, root / "current.jsonl")
            provider = FakeProvider(["已继续"], delay_seconds=0)
            session = CodingSession(provider, provider.get_models()[0], [], current, auto_compact=False)
            terminal = InteractiveTerminal(session, Console())
            self.assertTrue(await terminal._command("/sessions"))
            self.assertFalse(terminal._show_session_menu)
            self.assertEqual(len(terminal._recent_sessions), 1)
            self.assertEqual(terminal._recent_sessions[0].task_status, "interrupted")
            self.assertEqual(terminal._recent_sessions[0].title, "完成测试任务")
            self.assertEqual(terminal._resume_request, ResumeRequest(old_path))

            restored = SessionManager.load(old_path)
            resumed = CodingSession(provider, provider.get_models()[0], [], restored, auto_compact=False)
            continued = InteractiveTerminal(resumed, Console())
            await continued._command("/continue")
            outcome = await continued._active
            self.assertEqual(outcome.exit_code, 0)
            self.assertEqual(restored.build_context().messages[0].content, "完成测试任务")
            self.assertEqual(restored.current_task()[1], "stop")
            self.assertEqual(current.build_context().messages, [])

    async def test_picker_keeps_current_session_when_target_locked(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = SessionManager.create(root, root / "old.jsonl")
            old.append_message(UserMessage(content="任务", timestamp=1), task_start=True)
            current = SessionManager.create(root, root / "current.jsonl")
            provider = FakeProvider([], delay_seconds=0)
            session = CodingSession(provider, provider.get_models()[0], [], current, auto_compact=False)
            terminal = InteractiveTerminal(session, Console())
            with patch("citrus_code.cli.terminal.session_lease", side_effect=RuntimeError("locked")):
                with self.assertRaisesRegex(ValueError, "locked"):
                    await terminal._command("/sessions")
            self.assertIsNone(terminal._resume_request)
            self.assertIs(terminal.session, session)

    async def test_recent_sessions_ignores_empty_sessions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            SessionManager.create(root, root / "empty.jsonl")
            self.assertEqual(recent_sessions(root), [])

    async def test_continue_restores_latest_task_then_runs_with_history(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = SessionManager.create(root, root / "old.jsonl")
            old.append_message(UserMessage(content="任务", timestamp=1), task_start=True)
            current = SessionManager.create(root, root / "new.jsonl")
            provider = FakeProvider(["继续完成"], delay_seconds=0)
            session = CodingSession(provider, provider.get_models()[0], [], current, auto_compact=False)
            terminal = InteractiveTerminal(session, Console())
            self.assertTrue(await terminal._command("/continue"))
            self.assertFalse(terminal._show_session_menu)
            self.assertIsNone(terminal._active)
            self.assertEqual(terminal._resume_request, ResumeRequest(old.file_path, continue_task=True))
            restored = SessionManager.load(old.file_path)
            self.assertTrue(recover_interrupted_task(restored))
            resumed = CodingSession(provider, provider.get_models()[0], [], restored, auto_compact=False)
            continued = InteractiveTerminal(resumed, Console())
            await continued._continue_restored_task()
            self.assertEqual((await continued._active).exit_code, 0)
            self.assertEqual(restored.build_context().messages[0].content, "任务")

    async def test_continue_does_not_resume_completed_session(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = SessionManager.create(root, root / "old.jsonl")
            old.append_message(UserMessage(content="已完成", timestamp=1), task_start=True)
            old.append_runtime("task_end", reason="stop")
            current = SessionManager.create(root, root / "new.jsonl")
            provider = FakeProvider([], delay_seconds=0)
            session = CodingSession(provider, provider.get_models()[0], [], current, auto_compact=False)
            terminal = InteractiveTerminal(session, Console())
            self.assertFalse(await terminal._command("/continue"))
            self.assertIsNone(terminal._resume_request)
            self.assertIsNone(terminal._active)

    async def test_continue_restored_rechecks_task_status(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manager = SessionManager.create(root, root / "session.jsonl")
            manager.append_message(UserMessage(content="已完成", timestamp=1), task_start=True)
            manager.append_runtime("task_end", reason="stop")
            provider = FakeProvider([], delay_seconds=0)
            session = CodingSession(provider, provider.get_models()[0], [], manager, auto_compact=False)
            terminal = InteractiveTerminal(session, Console())
            await terminal._continue_restored_task()
            self.assertIsNone(terminal._active)

    async def test_resume_request_passes_continue_flag_through_application(self):
        options = parse_options(["--fake", "test"])
        with patch.object(sys.modules["citrus_code.cli.main"], "_run_application_once", new_callable=AsyncMock,
                          side_effect=[ResumeRequest(Path("old.jsonl"), continue_task=True), 0]) as run:
            self.assertEqual(await run_application(options), 0)
            self.assertTrue(run.await_args_list[1].args[0].continue_after_resume)
            self.assertEqual(run.await_args_list[1].args[0].resume, "old.jsonl")

    async def test_sessions_selects_most_recent_even_if_older_task_interrupted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            unfinished = SessionManager.create(root, root / "unfinished.jsonl")
            unfinished.append_message(UserMessage(content="未完成任务", timestamp=1), task_start=True)
            completed = SessionManager.create(root, root / "completed.jsonl")
            completed.append_message(UserMessage(content="已完成任务", timestamp=1), task_start=True)
            completed.append_runtime("task_end", reason="stop")
            os.utime(unfinished.file_path, (1000000000, 1000000000))
            current = SessionManager.create(root, root / "current.jsonl")
            provider = FakeProvider([], delay_seconds=0)
            terminal = InteractiveTerminal(CodingSession(provider, provider.get_models()[0], [], current,
                                                          auto_compact=False), Console())
            self.assertTrue(await terminal._command("/sessions"))
            self.assertEqual(terminal._resume_request.path.name, "completed.jsonl")

    async def test_restore_last_turn_redraws_messages_and_tool_results(self):
        with tempfile.TemporaryDirectory() as folder:
            manager = SessionManager.create(Path(folder), Path(folder) / "session.jsonl")
            manager.append_message(UserMessage(content="旧任务", timestamp=1), task_start=True)
            manager.append_message(UserMessage(content="最新任务", timestamp=2), task_start=True)
            manager.append_message(AssistantMessage(
                content=[TextContent(text="正在检查"), ToolCall(id="t1", name="read", arguments={"path": "a.txt"})],
                api="fake", provider="fake", model="fake-text", usage=None, stop_reason="toolUse", timestamp=3,
            ))
            manager.append_message(ToolResultMessage(tool_call_id="t1", tool_name="read",
                                                    content=[TextContent(text="文件内容")], is_error=False, timestamp=4))
            provider = FakeProvider([], delay_seconds=0)
            session = CodingSession(provider, provider.get_models()[0], [], manager, auto_compact=False)
            console = Console()
            output = StringIO()
            console.rich.file = output
            console.restore_last_turn(session)
            rendered = output.getvalue()
            self.assertIn("最新任务", rendered)
            self.assertIn("正在检查", rendered)
            self.assertIn("read", rendered)
            self.assertIn("文件内容", rendered)
            self.assertNotIn("旧任务", rendered)

    async def test_welcome_displays_recovery_hint_in_both_sizes(self):
        console = Console()
        provider = FakeProvider([], delay_seconds=0)
        console.welcome(Path("."), provider.get_models()[0], fake=False, resumed=False,
                        interactive=True, resume_hint="发现未完成任务，输入 /continue 继续。")
        self.assertIn("/continue", console.welcome_ansi(110))
        self.assertIn("/continue", console.welcome_ansi(110, compact=True))


if __name__ == "__main__":
    unittest.main()
