import asyncio
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from citrus_code.agent.events import AgentEndEvent
from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, TextContent, ToolCall, ToolResultMessage
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.project_context import ProjectContextFile
from citrus_code.coding.session import SessionManager, SessionMessageEntry
from citrus_code.coding.session.recovery import recover_pending_tools
from citrus_code.coding.subagent import ExploreBatchTool, ExploreTool, child_session_path, completed_child_result
from citrus_code.cli.main import parse_options, run_application
from citrus_code.cli.render import Console


class ScriptedProvider(FakeProvider):
    def __init__(self, *, child_length=False):
        super().__init__([], delay_seconds=0)
        self.requests = []
        self.child_length = child_length

    async def stream(self, model, context, options=None):
        names = {tool.name for tool in context.tools}
        self.requests.append(context.model_copy(deep=True))
        if "agent" in names and not any(isinstance(message, ToolResultMessage) for message in context.messages):
            content = [ToolCall(id="call1", name="agent", arguments={"prompt": "找入口"})]
            reason = "toolUse"
        elif "explore_agent" not in names and "agent" not in names:
            content = [TextContent(text="调查结果：入口位于 app.py")]
            reason = "length" if self.child_length else "stop"
        elif not any(isinstance(message, ToolResultMessage) for message in context.messages):
            content = [ToolCall(id="call1", name="explore_agent", arguments={"task": "找入口"})]
            reason = "toolUse"
        else:
            content = [TextContent(text="已收到调查结果")]
            reason = "stop"
        message = AssistantMessage(content=content, api=model.api, provider=model.provider, model=model.id,
                                   usage=None, stop_reason=reason, timestamp=0)
        yield DoneEvent(reason=reason, message=message)


class SubagentTest(unittest.IsolatedAsyncioTestCase):
    def create_parent(self, root, provider, context_files=None):
        manager = SessionManager.create(root, root / "parent.jsonl")
        session = CodingSession(provider, provider.get_models()[0], [], manager,
                                system_prompt="parent private instructions", auto_compact=False)
        session.replace_tools([ExploreTool(session, root, context_files)])
        return manager, session

    async def test_cli_assembles_subagent_tool_for_main_session(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = ScriptedProvider()
            options = parse_options(["--fake", "--cwd", str(root), "调查"])
            with patch.object(sys.modules["citrus_code.cli.main"], "FakeProvider", return_value=provider):
                self.assertEqual(await run_application(options), 0)
            sessions = list((root / ".citrus-code" / "sessions").glob("*.jsonl"))
            self.assertEqual(len(sessions), 1)
            manager = SessionManager.load(sessions[0])
            self.assertIn("调查结果", completed_child_result(manager, "call1"))

    async def test_five_subagents_execute_concurrently_and_six_are_rejected(self):
        class BatchProvider(FakeProvider):
            def __init__(self):
                super().__init__([], delay_seconds=0)
                self.active = 0
                self.peak = 0
                self.all_started = asyncio.Event()

            async def stream(self, model, context, options=None):
                if "explore_agents" in {tool.name for tool in context.tools}:
                    if not any(isinstance(m, ToolResultMessage) for m in context.messages):
                        content = [ToolCall(id="batch", name="explore_agents", arguments={
                            "tasks": [{"task": f"调查 {i}"} for i in range(5)]})]
                        reason = "toolUse"
                    else:
                        content, reason = [TextContent(text="汇总完成")], "stop"
                else:
                    self.active += 1
                    self.peak = max(self.peak, self.active)
                    if self.active == 5:
                        self.all_started.set()
                    try:
                        await asyncio.wait_for(self.all_started.wait(), timeout=3)
                    finally:
                        self.active -= 1
                    content, reason = [TextContent(text="子任务完成")], "stop"
                message = AssistantMessage(content=content, api=model.api, provider=model.provider, model=model.id,
                                           usage=None, stop_reason=reason, timestamp=0)
                yield DoneEvent(reason=reason, message=message)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = BatchProvider()
            manager, session = self.create_parent(root, provider)
            batch = ExploreBatchTool(session, root)
            session.replace_tools([ExploreTool(session, root), batch])
            events = [event async for event in session.prompt("并行调查")]
            self.assertEqual(next(e for e in events if isinstance(e, AgentEndEvent)).reason, "stop")
            self.assertEqual(provider.peak, 5)
            result = next(m for m in manager.build_context().messages if isinstance(m, ToolResultMessage))
            self.assertFalse(result.is_error)
            self.assertEqual(result.content[0].text.count("状态：完成"), 5)
            for index in range(1, 6):
                self.assertTrue(child_session_path(manager, "batch", index).is_file())
            with self.assertRaises(ValueError):
                await batch.execute("unused", {"tasks": [{"task": str(i)} for i in range(6)]})

    async def test_separate_calls_share_five_slots_and_reach_parent(self):
        class SeparateProvider(FakeProvider):
            def __init__(self):
                super().__init__([], delay_seconds=0)
                self.active = 0
                self.peak = 0
                self.started_five = asyncio.Event()

            async def stream(self, model, context, options=None):
                if "explore_agent" in {tool.name for tool in context.tools}:
                    results = [m for m in context.messages if isinstance(m, ToolResultMessage)]
                    if not results:
                        content = [ToolCall(id=f"c{i}", name="explore_agent", arguments={"task": str(i)})
                                   for i in range(6)]
                        reason = "toolUse"
                    else:
                        self.assert_results = len(results)
                        content, reason = [TextContent(text="汇总")], "stop"
                else:
                    self.active += 1
                    self.peak = max(self.active, self.peak)
                    if self.active == 5:
                        self.started_five.set()
                    try:
                        await asyncio.wait_for(self.started_five.wait(), 3)
                        await asyncio.sleep(0.02)
                    finally:
                        self.active -= 1
                    content, reason = [TextContent(text="结果")], "stop"
                yield DoneEvent(reason=reason, message=AssistantMessage(
                    content=content, api=model.api, provider=model.provider, model=model.id,
                    usage=None, stop_reason=reason, timestamp=0))

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = SeparateProvider()
            manager, session = self.create_parent(root, provider)
            events = [event async for event in session.prompt("调查")]
            self.assertEqual(next(e for e in events if isinstance(e, AgentEndEvent)).reason, "stop")
            self.assertEqual(provider.peak, 5)
            self.assertEqual(provider.assert_results, 6)
            self.assertEqual(len([m for m in manager.build_context().messages if isinstance(m, ToolResultMessage)]), 6)

    async def test_cancel_separate_calls_stops_all_children(self):
        class WaitingProvider(FakeProvider):
            def __init__(self):
                super().__init__([], delay_seconds=0)
                self.active = 0
                self.ready = asyncio.Event()

            async def stream(self, model, context, options=None):
                if "explore_agent" in {tool.name for tool in context.tools}:
                    calls = [ToolCall(id=f"c{i}", name="explore_agent", arguments={"task": str(i)}) for i in range(3)]
                    yield DoneEvent(reason="toolUse", message=AssistantMessage(content=calls, api=model.api,
                        provider=model.provider, model=model.id, usage=None, stop_reason="toolUse", timestamp=0))
                else:
                    self.active += 1
                    if self.active == 3:
                        self.ready.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        self.active -= 1

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = WaitingProvider()
            manager, session = self.create_parent(root, provider)
            async def run():
                return [event async for event in session.prompt("调查")]
            task = asyncio.create_task(run())
            await asyncio.wait_for(provider.ready.wait(), 3)
            session.abort()
            events = await asyncio.wait_for(task, 3)
            self.assertEqual(next(e for e in events if isinstance(e, AgentEndEvent)).reason, "aborted")
            self.assertEqual(provider.active, 0)
            results = [m for m in manager.build_context().messages if isinstance(m, ToolResultMessage)]
            self.assertEqual(len(results), 3)
            self.assertTrue(all(m.is_error for m in results))

    async def test_subagent_can_continue_beyond_twelve_turns(self):
        class LongProvider(ScriptedProvider):
            async def stream(self, model, context, options=None):
                if "explore_agent" in {tool.name for tool in context.tools}:
                    async for event in super().stream(model, context, options):
                        yield event
                    return
                count = sum(isinstance(m, ToolResultMessage) for m in context.messages)
                if count < 12:
                    content = [ToolCall(id=f"progress{count}", name="update_progress", arguments={"steps": [
                        {"description": "调查", "status": "in_progress"}]})]
                    reason = "toolUse"
                else:
                    content, reason = [TextContent(text="第十三轮完成")], "stop"
                message = AssistantMessage(content=content, api=model.api, provider=model.provider, model=model.id,
                                           usage=None, stop_reason=reason, timestamp=0)
                yield DoneEvent(reason=reason, message=message)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = LongProvider()
            manager, session = self.create_parent(root, provider)
            events = [event async for event in session.prompt("调查")]
            self.assertEqual(next(e for e in events if isinstance(e, AgentEndEvent)).reason, "stop")
            self.assertIn("第十三轮完成", completed_child_result(manager, "call1"))

    async def test_limit_is_shared_across_simultaneous_batches(self):
        class LimitedProvider(FakeProvider):
            def __init__(self):
                super().__init__([], delay_seconds=0)
                self.active = 0
                self.peak = 0
                self.first_five = asyncio.Event()

            async def stream(self, model, context, options=None):
                self.active += 1
                self.peak = max(self.peak, self.active)
                if self.active >= 5:
                    self.first_five.set()
                try:
                    await asyncio.wait_for(self.first_five.wait(), timeout=3)
                    await asyncio.sleep(0.02)
                finally:
                    self.active -= 1
                message = AssistantMessage(content=[TextContent(text="完成")], api=model.api,
                                           provider=model.provider, model=model.id, usage=None,
                                           stop_reason="stop", timestamp=0)
                yield DoneEvent(reason="stop", message=message)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = LimitedProvider()
            manager, session = self.create_parent(root, provider)
            manager.append_message(AssistantMessage(content=[
                ToolCall(id="a", name="explore_agents", arguments={}),
                ToolCall(id="b", name="explore_agents", arguments={}),
            ], api="fake", provider="fake", model="fake-text", usage=None, stop_reason="toolUse", timestamp=0))
            first, second = ExploreBatchTool(session, root), ExploreBatchTool(session, root)
            args = {"tasks": [{"task": str(i)} for i in range(4)]}
            results = await asyncio.gather(first.execute("a", args), second.execute("b", args))
            self.assertEqual(provider.peak, 5)
            self.assertTrue(all(not result.is_error for result in results))

    async def test_batch_partial_result_is_error_and_recovery_keeps_finished_children(self):
        class PartialProvider(FakeProvider):
            def __init__(self):
                super().__init__([], delay_seconds=0)
                self.count = 0

            async def stream(self, model, context, options=None):
                self.count += 1
                if "explore_agents" in {tool.name for tool in context.tools}:
                    content = [ToolCall(id="batch", name="explore_agents", arguments={"tasks": [
                        {"task": "成功"}, {"task": "中断"}]})]
                    reason = "toolUse"
                else:
                    reason = "length" if context.messages[-1].content == "中断" else "stop"
                    content = [TextContent(text="已有结果")]
                message = AssistantMessage(content=content, api=model.api, provider=model.provider, model=model.id,
                                           usage=None, stop_reason=reason, timestamp=0)
                yield DoneEvent(reason=reason, message=message)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = PartialProvider()
            manager, session = self.create_parent(root, provider)
            session.replace_tools([ExploreBatchTool(session, root)])
            append = manager._store.append

            def fail_result(entry):
                if isinstance(entry, SessionMessageEntry) and isinstance(entry.message, ToolResultMessage):
                    self.assertTrue(entry.message.is_error)
                    raise OSError("parent write failed")
                append(entry)

            with patch.object(manager._store, "append", side_effect=fail_result):
                with self.assertRaises(OSError):
                    async for _ in session.prompt("调查"):
                        pass
            restored = SessionManager.load(root / "parent.jsonl")
            count = provider.count
            self.assertEqual(recover_pending_tools(restored), 1)
            result = restored.build_context().messages[-1]
            self.assertTrue(result.is_error)
            self.assertIn("状态：完成", result.content[0].text)
            self.assertIn("状态：未知或未完成", result.content[0].text)
            self.assertEqual(provider.count, count)

    async def test_cancelling_batch_stops_all_children(self):
        class WaitingBatchProvider(FakeProvider):
            def __init__(self):
                super().__init__([], delay_seconds=0)
                self.started = 0
                self.active = 0
                self.all_started = asyncio.Event()

            async def stream(self, model, context, options=None):
                if "explore_agents" in {tool.name for tool in context.tools}:
                    message = AssistantMessage(content=[ToolCall(id="batch", name="explore_agents", arguments={
                        "tasks": [{"task": str(i)} for i in range(5)]})], api=model.api,
                        provider=model.provider, model=model.id, usage=None, stop_reason="toolUse", timestamp=0)
                    yield DoneEvent(reason="toolUse", message=message)
                else:
                    self.started += 1
                    self.active += 1
                    if self.started == 5:
                        self.all_started.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        self.active -= 1

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = WaitingBatchProvider()
            manager, session = self.create_parent(root, provider)
            session.replace_tools([ExploreBatchTool(session, root)])

            async def run():
                return [event async for event in session.prompt("调查")]

            task = asyncio.create_task(run())
            await asyncio.wait_for(provider.all_started.wait(), timeout=3)
            session.abort()
            events = await asyncio.wait_for(task, timeout=3)
            self.assertEqual(next(e for e in events if isinstance(e, AgentEndEvent)).reason, "aborted")
            self.assertEqual(provider.active, 0)
            for index in range(1, 6):
                self.assertTrue(child_session_path(manager, "batch", index).is_file())
                self.assertIsNone(completed_child_result(manager, "batch", index))

    async def test_child_uses_isolated_context_read_only_tools_and_saved_session(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = ScriptedProvider()
            instructions = [ProjectContextFile(path=root / "AGENTS.md", content="follow project rules")]
            manager, session = self.create_parent(root, provider, instructions)
            events = [event async for event in session.prompt("parent private task")]
            self.assertEqual(next(e for e in events if isinstance(e, AgentEndEvent)).reason, "stop")
            child_context = provider.requests[1]
            self.assertEqual({tool.name for tool in child_context.tools},
                             {"read", "grep", "find", "ls", "update_progress"})
            self.assertNotIn("parent private", str(child_context.messages))
            self.assertIn("follow project rules", str(child_context.messages))
            self.assertIn("找入口", str(child_context.messages))
            child_path = child_session_path(manager, "call1")
            self.assertTrue(child_path.is_file())
            self.assertEqual(SessionManager.load(child_path).current_task()[1], "stop")
            self.assertIn("调查结果", completed_child_result(manager, "call1"))
            self.assertIn("调查结果", str(manager.build_context().messages))

    async def test_cli_renders_child_activity_and_restores_it(self):
        class ReadProvider(ScriptedProvider):
            async def stream(self, model, context, options=None):
                names = {tool.name for tool in context.tools}
                if "explore_agent" not in names and not any(isinstance(m, ToolResultMessage) for m in context.messages):
                    message = AssistantMessage(
                        content=[ToolCall(id="read1", name="read", arguments={"path": "a.txt"})],
                        api=model.api, provider=model.provider, model=model.id, usage=None,
                        stop_reason="toolUse", timestamp=0,
                    )
                    yield DoneEvent(reason="toolUse", message=message)
                    return
                async for event in super().stream(model, context, options):
                    yield event

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.txt").write_text("data", encoding="utf-8")
            provider = ReadProvider()
            manager, session = self.create_parent(root, provider)
            console = Console()
            live = StringIO()
            console.rich.file = live
            session.replace_tools([ExploreTool(session, root, on_event=console.subagent_event)])
            async for event in session.prompt("调查"):
                console.event(event)
            text = live.getvalue()
            self.assertIn("子智能体", text)
            self.assertNotIn("a.txt", text)
            self.assertIn("子智能体 1 · 完成", text)
            self.assertNotIn("Child session:", text)
            restored = StringIO()
            console.rich.file = restored
            console.restore_last_turn(session)
            self.assertNotIn("a.txt", restored.getvalue())
            self.assertEqual(manager.current_task()[1], "stop")

    async def test_display_callback_error_does_not_fail_subagent(self):
        async def failing_display(call_id, event):
            raise RuntimeError("display error")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = ScriptedProvider()
            manager, session = self.create_parent(root, provider)
            session.replace_tools([ExploreTool(session, root, on_event=failing_display)])
            events = [event async for event in session.prompt("调查")]
            self.assertEqual(next(e for e in events if isinstance(e, AgentEndEvent)).reason, "stop")
            result = next(m for m in manager.build_context().messages if isinstance(m, ToolResultMessage))
            self.assertFalse(result.is_error)

    async def test_child_activity_is_visible_before_child_finishes(self):
        waiting = asyncio.Event()
        release = asyncio.Event()

        class PausedProvider(ScriptedProvider):
            async def stream(self, model, context, options=None):
                names = {tool.name for tool in context.tools}
                if "explore_agent" not in names:
                    if not any(isinstance(m, ToolResultMessage) for m in context.messages):
                        message = AssistantMessage(
                            content=[ToolCall(id="read1", name="read", arguments={"path": "a.txt"})],
                            api=model.api, provider=model.provider, model=model.id, usage=None,
                            stop_reason="toolUse", timestamp=0,
                        )
                        yield DoneEvent(reason="toolUse", message=message)
                        return
                    waiting.set()
                    await release.wait()
                async for event in super().stream(model, context, options):
                    yield event

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.txt").write_text("data", encoding="utf-8")
            provider = PausedProvider()
            manager, session = self.create_parent(root, provider)
            console = Console()
            output = StringIO()
            console.rich.file = output
            session.replace_tools([ExploreTool(session, root, on_event=console.subagent_event)])

            async def run():
                async for event in session.prompt("调查"):
                    console.event(event)

            task = asyncio.create_task(run())
            try:
                await asyncio.wait_for(waiting.wait(), timeout=3)
                self.assertNotIn("a.txt", output.getvalue())
                self.assertIn("子智能体 1 · 运行中", console.subagent_status)
                self.assertIn("s", console.subagent_status)
                self.assertIn("子智能体", console.phase)
                self.assertFalse(task.done())
            finally:
                release.set()
                await asyncio.wait_for(task, timeout=3)
            self.assertEqual(manager.current_task()[1], "stop")

    async def test_parallel_child_activity_displays_each_index(self):
        class BatchReadProvider(FakeProvider):
            async def stream(self, model, context, options=None):
                names = {tool.name for tool in context.tools}
                has_result = any(isinstance(m, ToolResultMessage) for m in context.messages)
                if "explore_agents" in names and not has_result:
                    content = [ToolCall(id="batch", name="explore_agents", arguments={"tasks": [
                        {"task": "一"}, {"task": "二"}]})]
                    reason = "toolUse"
                elif "explore_agents" not in names and not has_result:
                    content = [ToolCall(id="read", name="read", arguments={"path": "a.txt"})]
                    reason = "toolUse"
                else:
                    content, reason = [TextContent(text="调查完成")], "stop"
                message = AssistantMessage(content=content, api=model.api, provider=model.provider, model=model.id,
                                           usage=None, stop_reason=reason, timestamp=0)
                yield DoneEvent(reason=reason, message=message)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.txt").write_text("data", encoding="utf-8")
            provider = BatchReadProvider([], delay_seconds=0)
            manager, session = self.create_parent(root, provider)
            console = Console()
            output = StringIO()
            console.rich.file = output
            session.replace_tools([ExploreBatchTool(session, root, on_event=console.subagent_event)])
            async for event in session.prompt("调查"):
                console.event(event)
            self.assertIn("子智能体 1 · 完成", output.getvalue())
            self.assertIn("子智能体 2 · 完成", output.getvalue())
            self.assertNotIn("a.txt", output.getvalue())
            self.assertIn("子智能体 1", output.getvalue())
            self.assertEqual(manager.current_task()[1], "stop")

    async def test_child_cannot_execute_a_hallucinated_write_tool(self):
        class WriteAttemptProvider(ScriptedProvider):
            async def stream(self, model, context, options=None):
                names = {tool.name for tool in context.tools}
                if "explore_agent" not in names and not any(isinstance(m, ToolResultMessage) for m in context.messages):
                    message = AssistantMessage(
                        content=[ToolCall(id="bad", name="write", arguments={"path": "bad.txt", "content": "bad"})],
                        api=model.api, provider=model.provider, model=model.id, usage=None,
                        stop_reason="toolUse", timestamp=0,
                    )
                    yield DoneEvent(reason="toolUse", message=message)
                    return
                async for event in super().stream(model, context, options):
                    yield event

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = WriteAttemptProvider()
            manager, session = self.create_parent(root, provider)
            async for _ in session.prompt("调查"):
                pass
            self.assertFalse((root / "bad.txt").exists())
            child = SessionManager.load(child_session_path(manager, "call1"))
            result = next(m for m in child.build_context().messages if isinstance(m, ToolResultMessage))
            self.assertTrue(result.is_error)

    async def test_completed_child_is_recovered_without_reexecution(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = ScriptedProvider()
            manager, session = self.create_parent(root, provider)
            append = manager._store.append

            def fail_parent_result(entry):
                if isinstance(entry, SessionMessageEntry) and isinstance(entry.message, ToolResultMessage):
                    raise OSError("parent result write failed")
                append(entry)

            with patch.object(manager._store, "append", side_effect=fail_parent_result):
                with self.assertRaises(OSError):
                    async for _ in session.prompt("调查"):
                        pass
            restored = SessionManager.load(root / "parent.jsonl")
            before = len(provider.requests)
            self.assertEqual(recover_pending_tools(restored), 1)
            self.assertEqual(len(provider.requests), before)
            result = restored.build_context().messages[-1]
            self.assertFalse(result.is_error)
            self.assertIn("调查结果", result.content[0].text)
            self.assertEqual(recover_pending_tools(restored), 0)

    async def test_incomplete_child_is_not_reported_as_success(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = ScriptedProvider(child_length=True)
            manager, session = self.create_parent(root, provider)
            events = [event async for event in session.prompt("调查")]
            self.assertEqual(next(e for e in events if isinstance(e, AgentEndEvent)).reason, "stop")
            result = next(m for m in manager.build_context().messages if isinstance(m, ToolResultMessage))
            self.assertTrue(result.is_error)
            self.assertIsNone(completed_child_result(manager, "call1"))

    async def test_cancelling_parent_cancels_child_without_rerun(self):
        started = asyncio.Event()

        class WaitingProvider(ScriptedProvider):
            async def stream(self, model, context, options=None):
                if "explore_agent" not in {tool.name for tool in context.tools}:
                    started.set()
                    await asyncio.Event().wait()
                async for event in super().stream(model, context, options):
                    yield event

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            provider = WaitingProvider()
            manager, session = self.create_parent(root, provider)

            async def run():
                return [event async for event in session.prompt("调查")]

            task = asyncio.create_task(run())
            await asyncio.wait_for(started.wait(), timeout=3)
            session.abort()
            events = await asyncio.wait_for(task, timeout=3)
            self.assertEqual(next(e for e in events if isinstance(e, AgentEndEvent)).reason, "aborted")
            self.assertTrue(child_session_path(manager, "call1").is_file())
            self.assertIsNone(completed_child_result(manager, "call1"))


if __name__ == "__main__":
    unittest.main()
