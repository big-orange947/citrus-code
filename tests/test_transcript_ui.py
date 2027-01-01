import unittest
from functools import partial
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from prompt_toolkit.data_structures import Point
from prompt_toolkit.formatted_text import fragment_list_to_text
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from rich.cells import cell_len
from rich.console import Console as RichConsole

from citrus_code.agent.events import AgentEndEvent, MessageAcceptedEvent, ModelEvent, ToolExecutionEndEvent, ToolExecutionStartEvent
from citrus_code.agent.types import ToolRunResult
from citrus_code.ai.events import DoneEvent, ReasoningDeltaEvent, TextStartEvent, ToolCallStartEvent
from citrus_code.ai.types import AssistantMessage, TextContent, ToolCall, ToolResultMessage, UserMessage
from citrus_code.cli.output import TerminalOutput
from citrus_code.cli.preview import TranscriptControl
from citrus_code.cli.render import Console
from citrus_code.cli.terminal import InteractiveTerminal
from citrus_code.coding.workspace import SharedWorkspace


TABLE = """
| 层 | 目录 | Crates | 数量 |
| --- | --- | --- | ---: |
| core | `core/crates/` | layerfs-types, layerfs-content, layerfs-tree, layerfs-telemetry | 4 |
| api | `api/crates/` | layerfs-cli, layerfs-node | 2 |
"""


class TranscriptTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.console = Console()
        prompt = SimpleNamespace(app=SimpleNamespace(invalidate=lambda: None,
                                 output=SimpleNamespace(get_size=lambda: SimpleNamespace(rows=30))))
        self.output = TerminalOutput(StringIO(), prompt, managed_screen=True)
        self.console.rich.file = self.output
        self.console.set_preview_listener(lambda: None)
        self.console._welcome_context = (Path.cwd(), "demo", False)

    def screen(self, width=96):
        lines = self.output.transcript_lines(width)
        return "\n".join("".join(part[1] for part in row) for row in lines)

    def tool(self, name, value, text, failed=False):
        args = {"path": value} if name != "powershell" else {"command": value, "description": "运行测试"}
        call = ToolCall(id="id", name=name, arguments=args)
        message = ToolResultMessage(tool_call_id="id", tool_name=name, timestamp=0,
                                    content=[TextContent(text=text)], is_error=failed)
        self.console._display_result(call, message, 0.2)

    async def test_live_rows_update_in_place_when_parallel_calls_finish_out_of_order(self):
        with patch("citrus_code.cli.render.time") as clock, patch("citrus_code.cli.output.time", clock):
            clock.monotonic.return_value = 10
            self.console.begin_turn(None)
            call = ToolCall(id="a", name="powershell", arguments={"description": "查询配置", "command": "echo data"})
            lookup = ToolCall(id="b", name="tool_call", arguments={"name": "web_fetch", "arguments": {"url": "private"}})
            self.console.event(ToolExecutionStartEvent(call=call))
            clock.monotonic.return_value = 13
            self.console.event(ToolExecutionStartEvent(call=lookup))
            clock.monotonic.return_value = 14.8
            screen = self.screen()
            self.assertIn("powershell  查询配置  执行中  4.8s", screen)
            self.assertIn("web_fetch", screen)
            self.assertIn("执行中  1.8s", screen)
            self.assertNotIn("powershell", self.console.activity)
            self.assertIn("4.8s", self.screen(36))
            self.assertTrue(self.output.toggle_at(1))
            self.assertIn("echo data", self.screen())
            for current in (lookup, call):
                message = ToolResultMessage(tool_call_id=current.id, tool_name=current.name, timestamp=0,
                                            content=[TextContent(text="result")], is_error=current is lookup)
                self.console.event(ToolExecutionEndEvent(call=current, result=ToolRunResult(message=message)))
                clock.monotonic.return_value += 1
            final = self.screen()
            self.assertNotIn("执行中", final)
            self.assertIn("1 次失败", final)
            self.assertIn("查询配置  5.8s", final)
            self.assertEqual(final.count("查询配置"), 1)
            self.assertIn("echo data", final)
            self.assertLess(final.index("查询配置"), final.index("×  web_fetch"))

    async def test_running_row_visible_under_folded_group_and_stops_on_interruption(self):
        self.console.begin_turn(None)
        for i in range(5):
            self.tool("read", f"file{i}", "result")
        call = ToolCall(id="slow", name="grep", arguments={"pattern": "needle"})
        self.console.event(ToolExecutionStartEvent(call=call))
        self.assertIn("needle  执行中", self.screen())
        self.assertNotIn("file0", self.screen())
        self.console.end_turn()
        self.assertNotIn("执行中", self.screen())
        self.assertIn("1 次失败", self.screen())
        self.assertTrue(self.output.toggle_at(1))
        self.assertIn("调用中断", self.screen())
        self.assertEqual(self.screen().count("needle"), 1)

    async def test_live_group_toggle_and_boundaries(self):
        self.console.begin_turn("分析架构")
        self.tool("read", str(Path.cwd() / "first.py"), "first line\nsecond line")
        await self.output.drain()
        self.assertNotIn(str(Path.cwd()), self.screen())
        self.tool("read", "second.py", "second data")
        self.tool("powershell", "uv run check", "missing module\nexit 1", True)
        await self.output.drain()
        self.tool("edit", "third.py", "saved patch")
        self.tool("ls", "src", "tools")
        self.console.finish_response("完成检查")
        await self.output.drain()
        compact = self.screen()
        for word in ("分析架构", "读取 2 次", "命令 1 次", "1 次失败", "编辑 1 次", "完成检查"):
            self.assertIn(word, compact)
        self.assertNotIn("missing module", compact)
        self.assertNotIn("third.py", compact)
        self.assertNotIn("uv run check", compact)
        self.assertNotIn("second line", compact)
        self.output.toggle_tools()
        expanded = self.screen()
        for word in ("first.py", "second line", "second.py", "uv run check", "exit 1", "saved patch"):
            self.assertEqual(expanded.count(word), 1)
        self.output.toggle_tools()
        self.assertEqual(self.screen(), compact)

    async def test_fifth_call_folds_only_its_step_and_preserves_nested_details(self):
        self.console.finish_response("检查源码")
        for index in range(4):
            self.tool("read", f"file{index}.py", f"content\nline{index}")
        first = self.screen()
        self.assertEqual(first.count("●  read"), 4)
        self.assertNotIn("✓", first)
        self.tool("powershell", "uv run check", "error details\nexit 1", True)
        self.assertNotIn("file0.py", self.screen())
        self.tool("grep", "src", "result")
        self.console.finish_response("补充验证")
        self.tool("read", "sample.py", "sample")
        compact = self.screen()
        self.assertIn("1 次失败   读取 4 次   命令 1 次   搜索 1 次", compact)
        self.assertIn("sample.py", compact)
        control = TranscriptControl(self.output)

        def click(label):
            row = next(i for i, line in enumerate(self.screen().splitlines()) if label in line)
            for event in (MouseEventType.MOUSE_DOWN, MouseEventType.MOUSE_UP):
                control.mouse_handler(MouseEvent(Point(5, row), event, MouseButton.LEFT, frozenset()))

        click("读取 4 次")
        self.assertIn("error details", self.screen())
        self.assertNotIn("exit 1", self.screen())
        click("file2.py")
        self.assertIn("line2", self.screen())
        self.assertNotIn("line1", self.screen())
        click("读取 4 次")
        self.assertEqual(compact, self.screen())
        self.assertTrue(all(cell_len(row) <= 32 for row in self.screen(32).splitlines()))
        click("工作过程")
        self.assertNotIn("sample.py", self.screen())
        click("工作过程")
        click("读取 4 次")
        self.assertIn("line2", self.screen())
        self.assertNotIn("line1", self.screen())
        self.assertIn("sample.py", self.screen())

    async def test_two_long_groups_open_independently(self):
        for name in ("read", "grep"):
            self.console.finish_response("step " + name)
            for index in range(5):
                self.tool(name, f"{name}{index}.py", "data")
        rows = self.screen().splitlines()
        self.output.toggle_at(next(i for i, row in enumerate(rows) if "搜索 5 次" in row))
        self.assertNotIn("read0.py", self.screen())
        self.assertIn("grep0.py", self.screen())
        self.tool("grep", "last.py", "data")
        self.assertIn("搜索 6 次", self.screen())
        self.assertIn("last.py", self.screen())

    async def test_user_work_and_final_reply_have_distinct_markers(self):
        def reply(text, reason="stop", provisional=False):
            message = AssistantMessage(content=[TextContent(text=text)], api="fake", provider="fake",
                                       model="fake", timestamp=1, usage=None, stop_reason=reason)
            self.console.event(ModelEvent(event=DoneEvent(reason=reason, message=message), provisional=provisional))

        self.console.begin_turn("查看项目")
        reply("完成第一步", "toolUse")
        reply("临时答复", provisional=True)
        reply("继续检查")
        self.console.event(MessageAcceptedEvent(source="steering", message=UserMessage(content="换个问题", timestamp=2)))
        reply("检查结果")
        separator = "─" * 96
        self.assertNotIn(separator, self.screen())
        self.console.event(AgentEndEvent(reason="stop", messages=[]))
        text = self.screen()
        self.assertIn("你 › 查看项目", text)
        self.assertIn("你 › 换个问题", text)
        self.assertIn("◆  完成第一步", text)
        self.assertEqual(text.count("工作过程"), 1)
        self.assertNotIn("思考 ", text)
        self.assertNotIn("临时答复", text)
        self.assertNotIn("最终答复", text)
        self.assertEqual(text.count(separator), 1)
        self.assertLess(text.index(separator), text.index("检查结果"))
        reply("部分结果", "length")
        self.console.event(AgentEndEvent(reason="length", messages=[]))
        self.assertEqual(self.screen().count(separator), 1)

    async def test_table_reflows_without_rerunning_tools(self):
        self.console.finish_response(TABLE)
        wide = self.screen()
        for symbol in ("┌", "┐", "└", "┘", "┼", "│"):
            self.assertIn(symbol, wide)
        for width in (72, 48, 36, 24):
            screen = self.screen(width)
            self.assertTrue(all(cell_len(line) <= width for line in screen.splitlines()))
            self.assertIn("layerfs-telemetry", "".join(screen.split()).replace("│", ""))
        self.assertNotIn("┌", self.screen(32))
        self.assertEqual(wide, self.screen())

    async def test_click_only_changes_selected_tool_and_ignores_drag(self):
        self.tool("read", "test.py", "input\nsecret a")
        self.tool("read", "next.py", "input\nsecret b")
        self.tool("edit", "next.py", "edit details")
        control = TranscriptControl(self.output)
        before = self.screen()

        def click(y, end, button=MouseButton.LEFT):
            control.mouse_handler(MouseEvent(Point(3, y), MouseEventType.MOUSE_DOWN, button, frozenset()))
            control.mouse_handler(MouseEvent(Point(3, end), MouseEventType.MOUSE_UP, MouseButton.NONE, frozenset()))

        click(0, 1)
        click(0, 0, MouseButton.RIGHT)
        self.assertEqual(self.screen(), before)
        click(2, 2)
        self.assertIn("secret b", self.screen())
        self.assertNotIn("secret a", self.screen())
        self.assertNotIn("edit details", self.screen())
        second = next(i for i, row in enumerate(self.screen().splitlines()) if "edit " in row)
        click(second, second)
        self.assertIn("edit details", self.screen())
        click(2, 2)
        self.assertNotIn("secret b", self.screen())
        self.assertIn("edit details", self.screen())
        click(0, 0)
        self.assertNotIn("edit details", self.screen())
        self.assertNotIn("test.py", self.screen())
        click(0, 0)
        self.assertIn("edit details", self.screen())
        self.assertNotIn("secret b", self.screen())

    @patch("citrus_code.cli.output.Console", partial(RichConsole, no_color=False))
    async def test_expanded_tool_shades_full_rows_and_collapses_from_any_detail_line(self):
        self.tool("read", "long.txt", "start\n" + "长内容\n" * 120 + "middle\n\nlast")
        self.tool("read", "next.txt", "another\nindependent")
        control = TranscriptControl(self.output)

        def click(row, col, end=None):
            control.mouse_handler(MouseEvent(Point(col, row), MouseEventType.MOUSE_DOWN, MouseButton.LEFT, frozenset()))
            control.mouse_handler(MouseEvent(Point(col if end is None else end, row),
                                             MouseEventType.MOUSE_UP, MouseButton.NONE, frozenset()))

        control.create_content(81, 16)
        click(2, 3)
        for width, target in ((80, "middle"), (50, ""), (96, "last")):
            click(1, 4)
            rows = self.output.transcript_lines(width)
            index = next(i for i, row in enumerate(rows) if "middle" in fragment_list_to_text(row))
            index += {"middle": 0, "": 1, "last": 2}[target]
            self.assertEqual(fragment_list_to_text(rows[index]).strip(), target)
            for i in (1, 2, index):
                self.assertEqual(cell_len(fragment_list_to_text(rows[i])), width)
                self.assertTrue(all("bg:#333436" in part[0] for part in rows[i] if part[1]))
            self.output.scroll(110)
            click(index, 3, 8)
            self.assertIn("middle", self.screen(width))
            click(index, width - 1)
            self.assertNotIn("middle", self.screen(width))
            self.assertIn("independent", self.screen(width))
            self.assertFalse(any("bg:" in part[0] for part in self.output.transcript_lines(width)[1]))
        self.assertFalse(self.output.toggle_at(len(self.output.transcript_lines()) - 1))

    async def test_append_to_expanded_group_matches_full_redraw(self):
        self.tool("read", "a", "one")
        self.tool("read", "b", "two")
        self.screen()
        self.output.toggle_at(1)
        self.tool("grep", "c", "three")
        self.tool("grep", "d", "four")
        self.tool("edit", "e", "five")
        appended = self.screen()
        self.assertIn("搜索 2 次", appended)
        self.assertIn("four", appended)
        self.screen(52)
        self.assertEqual(appended, self.screen())

    async def test_task_timer_only_counts_streamed_thinking_and_resets(self):
        msg = AssistantMessage(content=[], api="fake", provider="fake", model="fake",
                               timestamp=1, usage=None, stop_reason="pending")
        with patch("citrus_code.cli.render.time", autospec=True) as clock:
            clock.monotonic.return_value = 100.0
            self.console.begin_turn("任务 A")
            clock.monotonic.return_value = 101.0
            self.console.event(ModelEvent(event=ReasoningDeltaEvent(delta="first", partial=msg)))
            clock.monotonic.return_value = 102.0
            self.console.event(ModelEvent(event=ReasoningDeltaEvent(delta="next", partial=msg)))
            clock.monotonic.return_value = 103.0
            self.console.event(ModelEvent(event=ToolCallStartEvent(content_index=0, partial=msg)))
            self.console.finish_response("检查项目")
            self.tool("read", "app.py", "data")
            clock.monotonic.return_value = 113.0
            self.console.event(ModelEvent(event=ReasoningDeltaEvent(delta="second", partial=msg)))
            clock.monotonic.return_value = 116.5
            self.console.event(ModelEvent(event=TextStartEvent(content_index=0, partial=msg)))
            result = msg.model_copy(update={"content": [TextContent(text="结论")], "stop_reason": "stop"})
            self.console.event(ModelEvent(event=DoneEvent(reason="stop", message=result)))
            clock.monotonic.return_value = 119.0
            self.console.event(AgentEndEvent(reason="stop", messages=[result]))
            self.console.begin_turn("任务 B")
            self.console.finish_response("第二段工作")
            self.tool("edit", "other.py", "done")
            self.console.event(AgentEndEvent(reason="stop", messages=[]))
        rows = self.screen().splitlines()
        heading = next(i for i, row in enumerate(rows) if "工作过程" in row)
        self.assertIn("思考 5.5s", rows[heading])
        self.assertIn("总计 19.0s", rows[heading])
        self.output.toggle_at(heading)
        collapsed = self.screen()
        for word in ("任务 A", "思考 5.5s", "读取 1 次", "─" * 96, "结论", "第二段工作", "other.py"):
            self.assertIn(word, collapsed)
        for word in ("app.py", "检查项目"):
            self.assertNotIn(word, collapsed)
        self.assertNotIn("思考", collapsed.split("任务 B")[1])

    async def test_write_edit_and_patch_line_counts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            ws = SharedWorkspace(root, ["read", "write", "edit"])
            tools = {tool.name: tool for tool in ws.tools(include_patch=True)}

            async def change(name, args, counts):
                result = await tools[name].execute("id", args)
                msg = ToolResultMessage(tool_call_id="id", tool_name=name, timestamp=0,
                                        content=result.content, is_error=False)
                event = ToolExecutionEndEvent(call=ToolCall(id="id", name=name, arguments=args),
                                              result=ToolRunResult(message=msg, details=result.details))
                self.console.event(event)
                self.assertIn(counts, self.screen().splitlines()[-1])
                self.assertNotIn("line_changes", msg.model_dump_json())

            await change("write", {"path": "a.py", "content": "one\r\ntwo\r\n"}, "+2 -0")
            await change("write", {"path": "a.py", "content": "one\n"}, "+0 -1")
            await change("edit", {"path": "a.py", "edits": [{"oldText": "one", "newText": "1\n2"}]}, "+2 -1")
            await change("apply_patch", {"changes": [
                {"path": "a.py", "edits": [{"oldText": "2", "newText": "3"}]},
                {"path": "b.txt", "content": "example"},
            ]}, "+2 -1")
            self.output.toggle_tools()
            self.assertIn("b.txt  +1 -0", self.screen())

    async def test_toolbar_and_scroll_anchor(self):
        self.tool("read", "hello.txt", "line\n" * 20)
        self.console.finish_response("first\n\nsecond\n\nthird")
        self.screen()
        self.output.scroll(-2)
        self.output.toggle_tools()
        self.assertTrue(self.output.scrolled)
        self.assertIn("second", self.screen().split("\n")[self.output.transcript_cursor().y - 1])
        session = SimpleNamespace(compaction=None, has_queued_messages=lambda: False, model=None)
        models = SimpleNamespace(effort_for=lambda _: "max")
        self.console.model_display_name = "DeepSeek V4.1 Flash"
        terminal = InteractiveTerminal(session, self.console, models)
        for width in (28, 48, 80, 120):
            line = fragment_list_to_text(terminal._toolbar(width, self.output))
            self.assertLessEqual(cell_len(line), width)
        self.assertIn("Ctrl+End", line)
        self.assertIn("Ctrl+O 折叠", line)
        self.assertIn("effort · max", line)
        toolbar = terminal._toolbar(120, self.output)
        button = next(part for part in toolbar if part[1] == "收起过程")
        button[2](MouseEvent(Point(0, 0), MouseEventType.MOUSE_DOWN, MouseButton.LEFT, frozenset()))
        self.assertNotIn("hello.txt", self.screen())
        self.assertIn("展开过程", fragment_list_to_text(terminal._toolbar(120, self.output)))
