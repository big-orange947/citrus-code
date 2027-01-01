import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from citrus_code.agent.hooks import AgentHooks
from citrus_code.agent.types import ToolExecutionResult
from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, TextContent, ToolCall, ToolResultMessage
from citrus_code.cli.main import parse_options, run_application
from citrus_code.cli.render import Console
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.session.recovery import recover_pending_tools
from citrus_code.coding.tools.lsp import LspTool, discover
from citrus_code.coding.workspace import SharedWorkspace


def edit(path, old="old", new="new"):
    return {"path": path, "edits": [{"oldText": old, "newText": new}]}


def batch(*changes):
    return ToolCall(id="batch", name="apply_patch", arguments={"changes": list(changes)})


class PatchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.workspace = SharedWorkspace(self.root, ["read", "edit", "write"])
        self.a = self.root / "a.txt"
        self.b = self.root / "b.txt"
        self.a.write_bytes(b"\xef\xbb\xbfold\r\nline\r\n")
        self.b.write_bytes(b"old")
        self.provider = FakeProvider([])
        self.manager = SessionManager.create(self.root, self.root / "session.jsonl")
        self.tools = self.workspace.tools(include_patch=True)
        self.session = CodingSession(self.provider, self.provider.get_models()[0], self.tools, self.manager,
                                     workspace=self.workspace, auto_compact=False, max_turns=1)
        self.addAsyncCleanup(self.session.subagents.close)

    async def run_call(self, call):
        return await self.session.agent._runner.execute(call, hooks=self.session._hooks)

    async def test_cli_patch_returns_diagnostics_in_the_same_tool_result(self):
        contexts = []
        source = "a\nb\nc\nd\ne\n"
        (self.root / "x.py").write_bytes(source.encode())
        config = self.root / "config.json"
        command = [sys.executable, "-u", str(Path(__file__).with_name("lsp_stub.py")), "push"]
        config.write_text(json.dumps({"web": {"enabled": False}, "lsp": {"servers": {"python": command}}}),
                          encoding="utf-8")

        async def scripted(provider, model, context, options=None):
            contexts.append(context.model_copy(deep=True))
            if len(contexts) == 1:
                block = batch(edit(str(self.root / "x.py"), source, "broken\n"), edit("a.txt"))
            else:
                block = TextContent(text="done")
            reason = "toolUse" if isinstance(block, ToolCall) else "stop"
            yield DoneEvent(reason=reason, message=AssistantMessage(
                content=[block], api=model.api, provider=model.provider, model=model.id, usage=None,
                stop_reason=reason, timestamp=2))

        with patch.object(FakeProvider, "stream", scripted), patch.object(Path, "home", return_value=self.root):
            options = parse_options(["--fake", "--config", str(config), "--cwd", str(self.root), "test"])
            self.assertEqual(await run_application(options), 0)
        self.assertEqual(len(contexts), 2)
        names = {tool.name for tool in contexts[0].tools}
        self.assertTrue({"apply_patch", "lsp"}.issubset(names))
        self.assertFalse({"tool_search", "tool_call"} & names)
        self.assertIn("优先直接调用一次 apply_patch", contexts[0].messages[0].content)
        self.assertIn("优先直接调用 lsp", contexts[0].messages[0].content)
        self.assertEqual(contexts[0].tools, contexts[-1].tools)
        results = [m for m in contexts[-1].messages if isinstance(m, ToolResultMessage)]
        self.assertEqual([r.tool_call_id for r in results], ["batch"])
        self.assertEqual(results[0].tool_name, "apply_patch")
        self.assertIn("x.py:1:2 error", results[0].content[-1].text)
        self.assertIn(b"new", self.a.read_bytes())

    async def test_direct_patch_and_shared_versions(self):
        self.assertIn("apply_patch", [d.name for d in self.session.agent._runner.get_definitions()])
        for tools in (self.workspace.tools(owner=1, include_patch=True),
                      SharedWorkspace(self.root, ["read"]).tools(include_patch=True)):
            self.assertNotIn("apply_patch", [tool.name for tool in tools])
        await self.run_call(ToolCall(id="read", name="read", arguments={"path": "a.txt"}))
        call = batch(edit("a.txt", new="one\ntwo"), {"path": "new/x.txt", "content": "private"})
        summary = Console._call_summary(None, call)
        self.assertIn("2 个文件", summary)
        self.assertNotIn("private", summary)
        result = await self.run_call(call)
        self.assertFalse(result.message.is_error, result.message)
        self.assertEqual(self.a.read_bytes(), b"\xef\xbb\xbfone\r\ntwo\r\nline\r\n")
        self.assertEqual((self.root / "new/x.txt").read_bytes(), b"private")
        follow = await self.run_call(ToolCall(id="edit", name="edit", arguments=edit("a.txt", "two", "three")))
        self.assertFalse(follow.message.is_error, follow.message)
        self.a.write_bytes(b"external")
        stale = await self.run_call(batch(edit("a.txt", "external")))
        self.assertTrue(stale.message.is_error)
        self.assertEqual(self.a.read_bytes(), b"external")

    async def test_absolute_paths_are_scoped_and_return_project_relative_names(self):
        directory = self.root / "layerfs" / "api" / "node"
        directory.mkdir(parents=True)
        package = directory / "package.json"
        package.write_bytes(b"old")
        created = directory / "test" / "package.test.mjs"
        result = await self.run_call(batch(edit(str(package)), edit("b.txt"),
                                           {"path": created.as_posix(), "content": "test"}))
        self.assertFalse(result.message.is_error, result.message)
        self.assertEqual(result.details["paths"], ["layerfs/api/node/package.json", "b.txt",
                                                   "layerfs/api/node/test/package.test.mjs"])
        self.assertEqual(package.read_bytes(), b"new")
        self.assertEqual(created.read_bytes(), b"test")
        with self.assertRaisesRegex(ValueError, "write_paths"):
            self.workspace.claim(1, (str(package),))

    async def test_absolute_paths_do_not_bypass_preflight_or_child_ownership(self):
        original = self.a.read_bytes()
        with tempfile.TemporaryDirectory() as folder:
            outside = Path(folder).resolve() / "outside.txt"
            for invalid in (edit(str(self.a)), {"path": str(outside), "content": "no"},
                            {"path": str(self.root / ".." / self.root.name / "new.txt"), "content": "no"},
                            {"path": str(self.root / ".git" / "config"), "content": "no"},
                            {"path": str(self.root / ".citrus-code" / "settings.json"), "content": "no"}):
                result = await self.run_call(batch(edit("a.txt"), invalid))
                self.assertTrue(result.message.is_error, invalid)
                self.assertNotIn("write_paths", result.message.content[0].text)
                self.assertEqual(self.a.read_bytes(), original)
                self.assertFalse(outside.exists())
        self.workspace.claim(2, ("b.txt",))
        result = await self.run_call(batch(edit("a.txt"), edit(str(self.b))))
        self.assertTrue(result.message.is_error)
        self.assertIn("#2", result.message.content[0].text)
        self.assertEqual(self.a.read_bytes(), original)
        self.assertEqual(self.b.read_bytes(), b"old")

    async def test_preflight_is_all_or_nothing(self):
        old = self.a.read_bytes()
        for invalid in (edit("b.txt", "missing"), edit("a.txt"), {"path": "b.txt", "content": "no"},
                        {"path": "../x", "content": "no"}, {"path": ".git/config", "content": "no"},
                        {"path": "bad/**", "content": "no"}, {"path": "both", "content": "no", "edits": []}):
            result = await self.run_call(batch(edit("a.txt"), {"path": "new/x", "content": "text"}, invalid))
            self.assertTrue(result.message.is_error, invalid)
            self.assertEqual(self.a.read_bytes(), old)
            self.assertFalse((self.root / "new").exists())
        self.workspace.claim(1, ("b.txt",))
        self.assertTrue((await self.run_call(batch(edit("a.txt"), edit("b.txt")))).message.is_error)
        self.workspace.release(1)
        self.workspace.mark_changed(("b.txt",))
        self.assertTrue((await self.run_call(batch(edit("a.txt"), edit("b.txt")))).message.is_error)
        self.assertEqual(self.a.read_bytes(), old)

    async def test_rollback_and_concurrent_modification(self):
        original = self.a.read_bytes()
        replace = os.replace
        for concurrent in (False, True):
            def fail_last(source, target):
                if target == self.b:
                    if concurrent:
                        self.a.write_bytes(b"external")
                    raise OSError("disk full")
                replace(source, target)

            with patch.object(os, "replace", fail_last):
                result = await self.run_call(batch(edit("a.txt"), {"path": "new/x", "content": "x"}, edit("b.txt")))
            self.assertTrue(result.message.is_error)
            self.assertFalse((self.root / "new").exists())
            self.assertEqual(self.a.read_bytes(), b"external" if concurrent else original)
            self.assertEqual(self.b.read_bytes(), b"old")
            if concurrent:
                self.assertIn("未能回滚", result.message.content[0].text)

    async def test_interrupted_result_recovers_per_file_without_replay(self):
        call = batch(edit(str(self.a)), edit("b.txt"), {"path": str(self.root / "c.txt"), "content": "private payload"})

        async def request(model, context, options=None):
            yield DoneEvent(reason="toolUse", message=AssistantMessage(
                content=[call], api=model.api, provider=model.provider, model=model.id, usage=None,
                stop_reason="toolUse", timestamp=2))

        append = self.manager.append_message

        def fail_result(message, **kwargs):
            if isinstance(message, ToolResultMessage):
                raise OSError("lost result")
            return append(message, **kwargs)

        with patch.object(self.provider, "stream", request), patch.object(self.manager, "append_message", fail_result):
            with self.assertRaisesRegex(OSError, "lost result"):
                async for _ in self.session.prompt("patch"):
                    pass
        evidence = next(self.root.glob("*.effects/*.json"))
        self.assertNotIn("private payload", evidence.read_text(encoding="utf-8"))
        self.b.write_bytes(b"old")
        (self.root / "c.txt").write_bytes(b"unrelated")
        manager = SessionManager.load(self.manager.file_path)
        self.assertEqual(recover_pending_tools(manager), 1)
        result = manager.build_context().messages[-1]
        self.assertTrue(result.is_error)
        lines = result.content[0].text.splitlines()
        for line, expected in zip(lines, ("预期写入结果一致", "仍为写入前", "禁止直接覆盖")):
            self.assertIn(expected, line)
        self.assertEqual(len(lines), 3)
        self.assertEqual(self.b.read_bytes(), b"old")
        self.assertEqual(recover_pending_tools(manager), 0)

    def enable_lsp(self, commands=None, **kwargs):
        command = (sys.executable, "-u", str(Path(__file__).with_name("lsp_stub.py")), "push")
        lsp = LspTool(self.root, commands or {"python": command}, **kwargs)
        self.addAsyncCleanup(lsp.close)
        self.session.replace_tools(self.tools + [lsp])
        return lsp

    async def test_check_permissions_before_diagnostics_and_recheck_after_wait(self):
        lsp = self.enable_lsp()
        first = self.root / "first.py"
        second = self.root / "second.py"
        first.write_bytes(b"old")
        second.write_bytes(b"old")
        call = batch(edit("first.py"), edit("second.py"))
        self.workspace.claim(2, ("second.py",))
        with patch.object(lsp, "execute") as execute:
            self.assertTrue((await self.run_call(call)).message.is_error)
            execute.assert_not_awaited()
        self.workspace.release(2)

        async def on_query(tool_call_id, arguments, *, full_diagnostics):
            self.assertTrue(full_diagnostics)
            second.write_bytes(b"external old")
            data = {"path": arguments["path"], "diagnostics": [], "total": 0}
            return ToolExecutionResult(content=[TextContent(text=json.dumps(data))])

        with patch.object(lsp, "execute", on_query):
            result = await self.run_call(call)
        self.assertTrue(result.message.is_error)
        self.assertIn("诊断期间发生变化", result.message.content[0].text)
        self.assertEqual(first.read_bytes(), b"old")
        self.assertEqual(second.read_bytes(), b"external old")

    async def test_edit_uses_live_server(self):
        self.enable_lsp()
        before = "a\nb\nc\nd\ne\n"
        (self.root / "x.py").write_bytes(before.encode())
        result = await self.run_call(ToolCall(id="e", name="edit", arguments=edit("x.py", before, "broken\n")))
        self.assertFalse(result.message.is_error)
        self.assertIn("x.py:1:2 error", result.message.content[-1].text)
        self.assertEqual(result.details["diagnostics"]["added"], 1)

    async def test_module_suffixes_receive_automatic_diagnostics(self):
        command = (sys.executable, "-u", str(Path(__file__).with_name("lsp_stub.py")), "push")
        self.enable_lsp({"javascript": command, "typescript": command})
        before = "a\nb\nc\nd\ne\n"
        for ext in ("mjs", "cjs", "mts", "cts"):
            path = self.root / f"package.test.{ext}"
            path.write_bytes(before.encode())
            result = await self.run_call(batch(edit(str(path), before, "broken\n")))
            self.assertFalse(result.message.is_error, result.message)
            self.assertIn(f"{path.name}:1:2 error", result.message.content[-1].text)

    async def test_large_snapshot_keeps_late_errors_and_caps_only_the_report(self):
        command = (sys.executable, "-u", str(Path(__file__).with_name("lsp_stub.py")), "many")
        lsp = self.enable_lsp({"python": command})
        before = "a\nb\nc\nd\ne\n"
        (self.root / "x.py").write_bytes(before.encode())
        query = {"action": "diagnostics", "path": "x.py", "limit": 50}
        manual = await self.run_call(ToolCall(id="manual", name="lsp", arguments=query))
        data = json.loads(manual.message.content[0].text)
        self.assertEqual((data["total"], len(data["diagnostics"])), (248, 50))
        with self.assertRaises(ValueError):
            await lsp.execute("manual", {**query, "full_diagnostics": True})
        result = await self.run_call(batch(edit("x.py", before, "broken\n")))
        self.assertEqual(result.details["diagnostics"], {"added": 11, "skipped": 0})
        report = result.message.content[-1].text
        self.assertNotIn("existing", report)
        self.assertIn("x.py:1:2 error", report.splitlines()[1])
        self.assertEqual(report.count("x.py:"), 8)

    async def test_real_python_diagnostics(self):
        commands = discover(self.root, {})
        if "python" not in commands:
            self.skipTest("no local Python language server")
        # Measure the edit against a live server. Cold startup under parallel CI
        # can legitimately exceed the automatic diagnostic budget.
        server = self.enable_lsp(commands)
        (self.root / "warmup.py").write_bytes(b"value = 1\n")
        await server.execute("warmup", {"action": "diagnostics", "path": "warmup.py"})
        result = await self.run_call(batch({"path": "x.py", "content": "def broken(:\n"}, edit("a.txt")))
        self.assertFalse(result.message.is_error)
        self.assertIn("x.py:1:", result.message.content[-1].text)

    async def test_only_new_findings_and_no_extra_model_messages(self):
        lsp = self.enable_lsp()
        (self.root / "x.py").write_bytes(b"old")
        old = {"severity": "warning", "message": "old issue", "line": 1, "column": 2}
        new = dict(old, severity="error", message="new issue")
        answers = [[old], [dict(old, line=3), new], [new]]

        async def query(tool_call_id, arguments, *, full_diagnostics):
            self.assertTrue(full_diagnostics)
            items = answers.pop(0)
            data = {"path": arguments["path"], "diagnostics": items, "total": len(items)}
            return ToolExecutionResult(content=[TextContent(text=json.dumps(data))])

        with patch.object(lsp, "execute", query):
            result = await self.run_call(batch(edit("x.py"), {"path": "y.py", "content": "foo"}))
        self.assertFalse(result.message.is_error)
        self.assertEqual(result.details["diagnostics"], {"added": 2, "skipped": 0})
        self.assertNotIn("old issue", result.message.content[-1].text)
        self.assertEqual(result.message.content[-1].text.count("new issue"), 2)
        self.assertEqual(result.message.tool_call_id, "batch")

    async def test_unavailable_or_disabled_and_policy(self):
        lsp = self.enable_lsp(auto_diagnostics=False)
        call = ToolCall(id="write", name="write", arguments={"path": "x.py", "content": "value = 1"})
        with patch.object(lsp, "execute", side_effect=asyncio.TimeoutError) as execute:
            self.assertFalse((await self.run_call(call)).message.is_error)
            execute.assert_not_awaited()
            lsp.auto_diagnostics = True
            self.session.replace_tools(self.tools + [lsp])
            call.arguments["content"] = "value = 2"
            result = await self.run_call(call)
            self.assertFalse(result.message.is_error)
            self.assertEqual((self.root / "x.py").read_bytes(), b"value = 2")
            self.assertEqual(result.details["diagnostics"], {"added": 0, "skipped": 1})
            execute.assert_awaited_once()
            hooks = AgentHooks()
            self.session._hooks = hooks
            hooks.before_tool = AsyncMock(side_effect=lambda call: None if call.name == "write" else "denied")
            self.assertTrue((await self.run_call(batch(edit("a.txt")))).details["blocked"])
            self.assertFalse((await self.run_call(call)).message.is_error)
            self.assertEqual([c.args[0].name for c in hooks.before_tool.await_args_list], ["apply_patch", "write", "lsp"])
            execute.assert_awaited_once()

    async def test_budget_exhaustion_does_not_undo_patch(self):
        lsp = self.enable_lsp()
        with patch("citrus_code.coding.diagnostics.PHASE_SECONDS", 0), patch.object(lsp, "execute") as execute:
            result = await self.run_call(batch({"path": "x.py", "content": "value = 42\n"}, edit("a.txt")))
        execute.assert_not_awaited()
        self.assertFalse(result.message.is_error)
        self.assertEqual(result.details["diagnostics"], {"added": 0, "skipped": 1})
        self.assertIn("未完成诊断对比", result.message.content[-1].text)
        self.assertEqual((self.root / "x.py").read_bytes(), b"value = 42\n")
        self.assertIn(b"new", self.a.read_bytes())
