import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, TextContent, ToolCall
from citrus_code.cli.main import parse_options, run_application
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.tools.lsp import LspTool, discover
from citrus_code.settings import SettingsStore


class LspTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.path = self.root / "example.py"
        self.path.write_text("def triple(n):\n    return n * 3\n\n\nvalue = triple(2)\n", encoding="utf-8")

    async def query(self, tool, action, **kwargs):
        result = await tool.execute("id", {"action": action, "path": "example.py", **kwargs})
        return json.loads(result.content[0].text)

    def test_compiled_servers_and_failed_shims(self):
        def locate(name, root):
            return name if name in ("rust-analyzer", "gopls", "clangd") else None

        with patch("citrus_code.coding.tools.lsp._executable", locate), patch.object(subprocess, "run") as run:
            commands = discover(self.root, {})
            self.assertEqual(commands, {"rust": ("rust-analyzer",), "go": ("gopls",),
                                        "c": ("clangd",), "cpp": ("clangd",)})
            self.assertEqual([call.args[0] for call in run.call_args_list], [
                ["rust-analyzer", "--version"], ["gopls", "version"], ["clangd", "--version"]])
            run.side_effect = [subprocess.CalledProcessError(1, "rust-analyzer"),
                               subprocess.TimeoutExpired("gopls", 3), OSError("unavailable")]
            self.assertEqual(discover(self.root, {}), {})
            run.side_effect = None
            run.reset_mock()
            commands = discover(self.root, {"rust": ["rust-analyzer", "--custom"], "c": ["clangd", "--custom"]})
            self.assertEqual(commands["rust"], ("rust-analyzer", "--custom"))
            self.assertEqual(commands["c"], ("clangd", "--custom"))
            self.assertEqual(commands["cpp"], ("clangd",))
            self.assertEqual(run.call_count, 2)

    async def test_local_python_server(self):
        commands = discover(self.root, {})
        if "python" not in commands:
            self.skipTest("no local Python language server")
        tool = LspTool(self.root, commands)
        self.addAsyncCleanup(tool.close)
        definition = await self.query(tool, "definition", line=5, column=10)
        self.assertEqual(definition["locations"][0]["line"], 1)
        refs = await self.query(tool, "references", line=1, column=6)
        self.assertIn(5, [r["line"] for r in refs["locations"]])
        hover = await self.query(tool, "hover", line=5, column=10)
        self.assertIn("triple", hover["hover"])
        self.path.write_text("def broken(:\n", encoding="utf-8")
        broken = await self.query(tool, "diagnostics")
        self.assertGreater(broken["total"], 0)
        self.path.write_text("value = 42\n", encoding="utf-8")
        clean = await self.query(tool, "diagnostics")
        self.assertEqual(clean["total"], 0)
        process = next(iter(tool.servers.values())).process
        await tool.close()
        self.assertIsNotNone(process.returncode)

    async def test_unauthorized_path_and_project_config(self):
        tool = LspTool(self.root, {"python": (sys.executable,)})
        with self.assertRaisesRegex(ValueError, "项目内"):
            await tool.execute("id", {"path": "../other.py", "action": "diagnostics"})
        with self.assertRaisesRegex(ValueError, "line"):
            await self.query(tool, "hover")
        self.assertFalse(tool.servers)
        config = self.root / ".citrus-code/settings.json"
        config.parent.mkdir()
        config.write_text('{"lsp":{"servers":{"python":["untrusted"]}}}', encoding="utf-8")
        with patch.object(Path, "home", return_value=self.root / "home"):
            with self.assertRaises(ValueError):
                SettingsStore(self.root).load()
        self.assertEqual(SettingsStore(self.root, config).load().lsp.servers, {"python": ["untrusted"]})

    def stub(self, mode):
        command = (sys.executable, "-u", str(Path(__file__).with_name("lsp_stub.py")), mode)
        tool = LspTool(self.root, {"python": command})
        self.addAsyncCleanup(tool.close)
        return tool

    async def test_cli_dispatch_and_read_only(self):
        seen = []

        async def scripted(provider, model, context, options=None):
            seen.append(context)
            if len(seen) == 1:
                block = ToolCall(id="lsp-id", name="lsp", arguments={
                    "action": "definition", "path": "example.py", "line": 5, "column": 10})
                reason = "toolUse"
            else:
                block, reason = TextContent(text="done"), "stop"
            yield DoneEvent(reason=reason, message=AssistantMessage(
                content=[block], api=model.api, provider=model.provider, model=model.id,
                usage=None, stop_reason=reason, timestamp=0))

        config = self.root / "test-settings.json"
        command = [sys.executable, "-u", str(Path(__file__).with_name("lsp_stub.py")), "pull"]
        config.write_text(json.dumps({"web": {"enabled": False}, "lsp": {"servers": {"python": command}}}),
                          encoding="utf-8")
        with patch.object(FakeProvider, "stream", scripted), patch.object(Path, "home", return_value=self.root):
            for mode in ("coding", "read-only"):
                opts = parse_options(["--fake", "--config", str(config), "--cwd", str(self.root), "--tools", mode, "test"])
                self.assertEqual(await run_application(opts), 0)
        self.assertEqual(len(seen), 3)
        self.assertEqual(seen[0].tools, seen[1].tools)
        self.assertIn("lsp", {t.name for t in seen[0].tools})
        self.assertEqual(seen[1].messages[-1].tool_name, "lsp")
        self.assertEqual(json.loads(seen[1].messages[-1].content[0].text)["locations"][0]["line"], 1)
        self.assertFalse({"tool_call", "apply_patch", "lsp"} & {t.name for t in seen[-1].tools})
        self.assertNotIn("apply_patch", seen[-1].messages[0].content)
        self.assertNotIn("lsp", seen[-1].messages[0].content)

    async def test_direct_registration_lazy_start_refresh_and_sync(self):
        tool = self.stub("push")
        provider = FakeProvider([])
        session = CodingSession(provider, provider.get_models()[0], [tool], SessionManager(self.root))
        runner = session.agent._runner
        self.assertIn("lsp", [d.name for d in runner.get_definitions()])
        self.assertFalse(tool.servers)
        call = ToolCall(id="diag", name="lsp", arguments={"path": "example.py", "action": "diagnostics"})
        first = await runner.execute(call)
        self.assertEqual(json.loads(first.message.content[0].text)["total"], 0)
        process = next(iter(tool.servers.values())).process
        self.path.write_text("broken\n", encoding="utf-8")
        session.replace_tools([tool])
        updated = await session.agent._runner.execute(call)
        diag = json.loads(updated.message.content[0].text)["diagnostics"][0]
        self.assertEqual((diag["message"], diag["line"], diag["column"]), ("错误", 1, 2))
        self.assertIs(next(iter(tool.servers.values())).process, process)
        await session.subagents.close()
        await tool.close()
        self.assertEqual(process.returncode, 0)

    async def test_nested_rust_workspace_waits_for_initial_index(self):
        workspace = self.root / "nested"
        crate = workspace / "crate"
        crate.mkdir(parents=True)
        (workspace / "Cargo.toml").touch()
        (crate / "Cargo.toml").touch()
        source = crate / "main.rs"
        source.write_bytes(self.path.read_bytes())
        command = (sys.executable, "-u", str(Path(__file__).with_name("lsp_stub.py")), "rust")
        tool = LspTool(self.root, {"rust": command})
        self.addAsyncCleanup(tool.close)
        result = await tool.execute("rust", {"action": "definition", "path": "nested/crate/main.rs",
                                             "line": 5, "column": 10})
        self.assertEqual(tool.servers[command].root, workspace)
        self.assertTrue(tool.servers[command].index_ready.is_set())
        self.assertEqual(json.loads(result.content[0].text)["locations"][0]["path"], "nested/crate/main.rs")

    async def test_pull_and_navigation(self):
        tool = self.stub("pull")
        result = await self.query(tool, "diagnostics")
        self.assertEqual(result["total"], 1)
        result = await self.query(tool, "definition", line=5, column=10)
        self.assertEqual(result["locations"], [{"path": "example.py", "line": 1, "column": 2}])
        result = await self.query(tool, "hover", line=1, column=6)
        self.assertEqual(result["hover"], "triple(n)")

    async def test_other_open_file_changed(self):
        tool = self.stub("pull")
        await self.query(tool, "diagnostics")
        original = next(iter(tool.servers.values())).process
        self.path.write_text("changed = 42\n", encoding="utf-8")
        (self.root / "other.py").write_text("import example\n", encoding="utf-8")
        await tool.execute("d", {"path": "other.py", "action": "diagnostics"})
        self.assertEqual(original.returncode, 0)
        self.assertIsNot(original, next(iter(tool.servers.values())).process)

    async def test_cancel_and_crash(self):
        tool = self.stub("stall")
        task = asyncio.create_task(self.query(tool, "hover", line=1, column=6))
        for _ in range(200):
            if tool.servers and next(iter(tool.servers.values())).documents:
                break
            await asyncio.sleep(0.02)
        process = next(iter(tool.servers.values())).process
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(tool.servers)
        self.assertIsNotNone(process.returncode)
        tool = self.stub("crash")
        with self.assertRaisesRegex(RuntimeError, "断开"):
            await self.query(tool, "definition", line=1, column=6)
        self.assertFalse(tool.servers)
