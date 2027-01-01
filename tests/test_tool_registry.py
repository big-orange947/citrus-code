import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

from citrus_code.agent.hooks import AgentHooks
from citrus_code.agent.tool_runner import ToolRunner
from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, TextContent, ToolCall, ToolDefinition, ToolResultMessage
from citrus_code.cli.main import parse_options, run_application
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.mcp import MCPManager, MCPTool
from citrus_code.coding.session import SessionManager
from citrus_code.coding.tool_registry import SEARCH_CHARS, SearchRequest, ToolDispatch, ToolRegistry, ToolSearch
from citrus_code.coding.workspace import SharedWorkspace


def sample(name, schema=None):
    connection = Mock()
    connection.call = AsyncMock(return_value=Mock(isError=False, content=[Mock(type="text", text="ok")]))
    definition = ToolDefinition(
        name="mcp_demo_" + name, description=f"Run {name} on a selected project.",
        parameters=schema or {"type": "object", "required": ["project"], "additionalProperties": False,
                              "properties": {"project": {"type": "string", "description": "Project name"}}},
    )
    return MCPTool("demo", connection, definition, name)


def size(tools):
    return len(json.dumps([t.get_definition().model_dump() for t in tools],
                          ensure_ascii=False, separators=(",", ":")).encode())


class RegistryTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(sys.version_info >= (3, 10), "MCP requires Python 3.10")
    async def test_cli_keeps_schemas_out_of_initial_request_and_prefix_stable(self):
        tool = sample("create_issue")
        requests = []

        async def refresh(manager):
            manager.tools = [tool]

        async def stream(provider, model, context, options=None):
            requests.append(context.model_copy(deep=True))
            if len(requests) == 1:
                block = ToolCall(id="search", name="tool_search", arguments={"query": "创建工单"})
            elif len(requests) == 2:
                match = json.loads(context.messages[-1].content[0].text)["results"][0]
                block = ToolCall(id="call", name="tool_call",
                                 arguments={"name": match["name"], "arguments": {"project": "citrus"}})
            else:
                block = TextContent(text="done")
            reason = "toolUse" if isinstance(block, ToolCall) else "stop"
            yield DoneEvent(reason=reason, message=AssistantMessage(
                content=[block], api=model.api, provider=model.provider, model=model.id,
                usage=None, stop_reason=reason, timestamp=1))

        with tempfile.TemporaryDirectory() as folder, patch.object(Path, "home", return_value=Path(folder)):
            with patch.object(MCPManager, "refresh", refresh), patch.object(FakeProvider, "stream", stream):
                code = await run_application(parse_options(["--fake", "--cwd", folder, "创建工单"]))
            self.assertEqual(code, 0)
        self.assertEqual(len(requests), 3)
        self.assertNotIn(tool.name, requests[0].model_dump_json())
        self.assertNotIn(tool.description, requests[0].model_dump_json())
        for request in requests[1:]:
            self.assertEqual(request.tools, requests[0].tools)
            # Providers send system content, not Citrus's local event timestamp.
            self.assertEqual(request.messages[0].content, requests[0].messages[0].content)
        results = [m for m in requests[-1].messages if isinstance(m, ToolResultMessage)]
        self.assertEqual([m.tool_name for m in results], ["tool_search", "tool_call"])
        self.assertEqual(results[-1].content[0].text, "ok")
        tool.connection.call.assert_awaited_once_with("create_issue", {"project": "citrus"})

    async def test_schema_budget_ranking_and_paging(self):
        tools = [sample(name) for name in ("browserScreenshot", "create_issue", "list_repositories", "read_file")]
        tools.extend(sample(f"other_{n}") for n in range(56))
        registry = ToolRegistry(tools, {"demo"}, lambda: None)
        wrappers = [ToolSearch(registry), ToolDispatch(registry)]
        self.assertLess(size(wrappers), size(tools) // 5)
        for query, expected in (("浏览器截图", "browserScreenshot"), ("创建工单", "create_issue"),
                                ("读取文件", "read_file"), ("list repositories", "list_repositories")):
            output = await wrappers[0].execute("id", {"query": query})
            result = json.loads(output.content[0].text)["results"]
            self.assertEqual(result[0]["name"], "mcp_demo_" + expected)
            self.assertLessEqual(len(result), 3)
        self.assertEqual(registry.rank("unmatched"), [])
        page = json.loads(registry.search(SearchRequest(query="*")))
        second = json.loads(registry.search(SearchRequest(query="*", offset=page["next_offset"])))
        self.assertEqual(len({row["name"] for row in page["results"] + second["results"]}), 6)
        for tool in tools:
            tool.connection.call.assert_not_awaited()

    async def test_never_cut_a_schema(self):
        tool = sample("large", {"type": "object", "description": "x" * SEARCH_CHARS})
        registry = ToolRegistry([tool], {"demo"}, lambda: None)
        output = registry.search(SearchRequest(query="large"))
        self.assertLessEqual(len(output), SEARCH_CHARS)
        self.assertIn("notice", json.loads(output)["results"][0])
        full = json.loads(registry.search(SearchRequest(query=tool.name)))
        self.assertEqual(full["results"][0]["parameters"], tool.definition.parameters)

    @unittest.skipUnless(sys.version_info >= (3, 10), "MCP requires Python 3.10")
    async def test_hooks_lease_validation_and_reload(self):
        tool = sample("read_file")
        fake = FakeProvider([])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            workspace = SharedWorkspace(root, ["read", "write", "edit", "bash"])
            hooks = AgentHooks()
            hooks.before_tool = AsyncMock(side_effect=lambda call: "blocked" if call.name == tool.name else None)
            session = CodingSession(fake, fake.get_models()[0], workspace.tools() + [tool], SessionManager(root),
                                    workspace=workspace, hooks=hooks, defer_mcp=True)
            runner = session.agent._runner
            before = runner.get_definitions()
            self.assertNotIn(tool.name, [d.name for d in before])
            self.assertNotIn("tool_call", [t.name for t in session.executor_tools([])[0]])
            call = ToolCall(id="target", name="tool_call", arguments={"name": tool.name, "arguments": {"project": "a"}})
            denied = await runner.execute(call, hooks=hooks)
            self.assertTrue(denied.details["blocked"])
            self.assertEqual([entry.args[0].name for entry in hooks.before_tool.await_args_list], ["tool_call", tool.name])
            hooks.before_tool = AsyncMock(return_value=None)
            for name, payload in (("write", {}), ("tool_call", {}), ("mcp_disabled", {}),
                                  (tool.name, {}), (tool.name, {"project": 5})):
                invalid = ToolCall(id="bad", name="tool_call", arguments={"name": name, "arguments": payload})
                self.assertTrue((await runner.execute(invalid)).message.is_error)
            await runner.execute(ToolCall(id="search", name="tool_search", arguments={"query": "read"}))
            workspace.claim(1, ("a.txt",))
            task = asyncio.create_task(runner.execute(call))
            await asyncio.sleep(0)
            tool.connection.call.assert_not_awaited()
            workspace.release(1)
            completed = await asyncio.wait_for(task, 2)
            self.assertEqual(completed.message.tool_name, "tool_call")
            self.assertEqual(completed.message.tool_call_id, "target")
            self.assertEqual(completed.message.content[0].text, "ok")
            tool.connection.call.assert_awaited_once_with("read_file", {"project": "a"})
            self.assertEqual(before, runner.get_definitions())
            session.replace_tools([sample("new")])
            self.assertTrue((await session.agent._runner.execute(call)).message.is_error)
            session.replace_tools([])
            self.assertFalse({"tool_call", "tool_search"} & {d.name for d in session.agent._runner.get_definitions()})
            await session.subagents.close()

    @unittest.skipUnless(sys.version_info >= (3, 10), "MCP requires Python 3.10")
    async def test_no_remote_schema_fetch(self):
        tool = sample("untrusted", {"$ref": "https://example.invalid/schema.json"})
        registry = ToolRegistry([tool], {"demo"}, lambda: None)
        result = await ToolRunner([ToolDispatch(registry)]).execute(ToolCall(
            id="1", name="tool_call", arguments={"name": tool.name, "arguments": {}}))
        self.assertTrue(result.message.is_error)
        tool.connection.call.assert_not_awaited()
