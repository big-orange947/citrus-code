import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path

from citrus_code.agent.hooks import AgentHooks
from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, NotificationMessage, TextContent, ToolCall, ToolResultMessage
from citrus_code.coding.agent_control import AgentControlTool
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.session.checkpoints import ChildRun
from citrus_code.coding.session.child_results import completed_child_result
from citrus_code.coding.session.recovery import recover_interrupted_task, recover_pending_tools
from citrus_code.coding.subagent import AgentArguments, DelegateTool
from citrus_code.coding.workspace import SharedWorkspace

SHELL = "powershell" if os.name == "nt" else "bash"


class Policy(AgentHooks):
    def __init__(self, deny=False):
        self.calls = []
        self.deny = deny

    async def before_tool(self, call):
        self.calls.append(call.name)
        if self.deny and call.name == SHELL:
            return "policy denied"
        return None


class Script(FakeProvider):
    def __init__(self, root):
        super().__init__([], delay_seconds=0)
        self.root = root
        self.parents = []
        self.children = []

    async def stream(self, model, context, options=None):
        if "agent" in {t.name for t in context.tools}:
            self.parents.append(context)
            if len(self.parents) == 1:
                block = ToolCall(id="job", name="agent", arguments={
                    "prompt": "run independent command", "subagent_type": "executor",
                })
            elif len(self.parents) == 2:
                for _ in range(300):
                    if (self.root / "ready").exists() or len(self.children) > 1:
                        break
                    await asyncio.sleep(0.02)
                block = ToolCall(id="release", name="write", arguments={"path": "release", "content": "ready"})
            else:
                block = TextContent(text="parent response")
        else:
            self.children.append(context)
            if len(self.children) == 1:
                command = (
                    "Set-Content ready yes; while (!(Test-Path release)) { Start-Sleep -Milliseconds 50 }; Write-Output finished"
                    if os.name == "nt" else
                    "echo yes > ready; while [ ! -f release ]; do sleep 0.05; done; echo finished"
                )
                block = ToolCall(id="cmd", name=SHELL, arguments={"command": command, "timeout": 15})
            else:
                block = TextContent(text="child summary")
        reason = "toolUse" if isinstance(block, ToolCall) else "stop"
        yield DoneEvent(reason=reason, message=AssistantMessage(
            content=[block], api=model.api, provider=model.provider, model=model.id,
            usage=None, stop_reason=reason, timestamp=0))


class ExecutorTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.manager = SessionManager.create(self.root, self.root / "parent.jsonl")
        self.provider = Script(self.root)
        self.policy = Policy()
        self.workspace = SharedWorkspace(self.root, ["read", "write", "edit", SHELL])
        self.session = CodingSession(self.provider, self.provider.get_models()[0], [], self.manager,
                                     workspace=self.workspace, hooks=self.policy, auto_compact=False)
        self.delegate = DelegateTool(self.session, self.root)
        self.control = AgentControlTool(self.session.subagents)
        self.session.replace_tools([*self.workspace.tools(), self.delegate, self.control])
        self.addAsyncCleanup(self.session.subagents.close)

    async def test_shell_is_concurrent_and_result_delivered_once(self):
        was_running = False
        async for event in self.session.prompt("run a background task"):
            if event.type == "tool_execution_start" and event.call.id == "release":
                result = await self.control.execute("s", {"action": "status", "agent_id": 1})
                info = json.loads(result.content[0].text)
                self.assertEqual(info["subagent_type"], "executor")
                self.assertEqual(info["active_tools"], [SHELL])
                self.assertTrue((self.root / "ready").is_file())
                self.assertFalse((self.root / "release").exists())
                with self.assertRaises(PermissionError):
                    self.workspace.claim(2, ("other.txt",))
                was_running = True
        self.assertTrue(was_running)
        self.assertEqual(event.reason, "stop")
        self.assertIn(SHELL, self.policy.calls)
        self.assertEqual({t.name for t in self.provider.children[0].tools},
                         {"read", "write", "edit", SHELL, "update_progress"})
        self.assertIn("finished", self.provider.children[-1].messages[-1].content[0].text)
        messages = self.manager.build_context().messages
        notices = [m for m in messages if isinstance(m, NotificationMessage)]
        self.assertEqual(len(notices), 1)
        self.assertIn("child summary", notices[0].content)
        record = self.session.subagents.get(1)
        self.assertEqual(ChildRun.load(record.path).shells, [SHELL])
        self.assertIn("Implementation result", completed_child_result(self.manager, "job"))
        self.assertEqual(self.session.subagents.list()[0].status, "completed")
        self.workspace.claim(2, ("other.txt",))
        self.workspace.release(2)

    async def test_inherits_tool_policy_without_parent_history(self):
        self.policy.deny = True
        async for _ in self.session.prompt("private parent note"):
            pass
        self.assertNotIn("private parent note", str(self.provider.children[0].messages))
        self.assertFalse((self.root / "ready").exists())
        result = self.provider.children[-1].messages[-1]
        self.assertTrue(result.is_error)
        self.assertIn("policy denied", result.content[0].text)

    async def test_cancel_shell_releases_workspace_and_parent_can_continue(self):
        async for event in self.session.prompt("cancel child"):
            if event.type == "tool_execution_start" and event.call.id == "release":
                self.assertTrue((self.root / "ready").exists())
                await asyncio.wait_for(self.control.execute("cancel", {"action": "cancel", "agent_id": 1}), 10)
                self.workspace.claim(2, ("next.txt",))
                self.workspace.release(2)
        self.assertEqual(event.reason, "stop")
        self.assertEqual(self.session.subagents.get(1).status, "cancelled")
        self.assertTrue((self.root / "release").exists())
        self.assertFalse(self.session.subagents.pending())

    async def test_no_escalation_or_scoped_shell(self):
        schema = self.delegate.get_definition().parameters["properties"]
        self.assertIn("executor", schema["subagent_type"]["enum"])
        for extra in ({"write_paths": ["out"]}, {"isolation": "worktree"}):
            with self.assertRaises(ValueError):
                await self.delegate.execute("bad", {"subagent_type": "executor", "prompt": "test", **extra})
        self.session.replace_tools([self.delegate])
        schema = self.delegate.get_definition().parameters["properties"]
        self.assertNotIn("executor", schema["subagent_type"]["enum"])
        with self.assertRaises(PermissionError):
            await self.delegate.execute("bad", {"subagent_type": "executor", "prompt": "test"})
        self.assertFalse(self.session.subagents.pending())

    async def test_resume_rejects_different_shell_grant(self):
        args = AgentArguments(prompt="test", subagent_type="executor")
        for names in ([], ["bash" if SHELL == "powershell" else "powershell"]):
            state = ChildRun(source_id="test", number=1, shells=names)
            with self.assertRaises(PermissionError):
                self.delegate._spawn(args, "job", self.root / "test.jsonl", state)
        self.assertFalse(self.session.subagents.pending())

    async def test_recover_receipt_then_resume_executor(self):
        stream = self.session.prompt("run a background task")
        async for event in stream:
            if event.type == "tool_execution_end":
                break
        record = self.session.subagents.get(1)
        snapshot = ChildRun.load(record.path)
        await stream.aclose()
        # Simulate abrupt exit before the first model call rather than a user cancellation.
        snapshot.save(record.path)
        manager = SessionManager.load(self.manager.file_path)
        self.assertEqual(recover_pending_tools(manager), 0)
        self.assertTrue(recover_interrupted_task(manager))
        resumed = CodingSession(self.provider, self.provider.get_models()[0], [], manager,
                                workspace=self.workspace, hooks=self.policy, auto_compact=False)
        resumed.replace_tools([*self.workspace.tools(), DelegateTool(resumed, self.root)])
        async for _ in resumed.prompt("continue", continuation=True):
            pass
        record = resumed.subagents.get(1)
        self.assertEqual(record.kind, "executor")
        self.assertEqual(record.status, "completed")
        self.assertEqual(record.checkpoint.resumes, 1)
        self.assertTrue(any(isinstance(m, ToolResultMessage) and m.tool_name == SHELL
                            for m in SessionManager.load(record.path).build_context().messages))
