import asyncio
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import fragment_list_to_text
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.cells import cell_len

from citrus_code.agent.events import ToolExecutionEndEvent, ToolExecutionStartEvent
from citrus_code.agent.types import ToolRunResult
from citrus_code.ai.types import TextContent, ToolCall, ToolResultMessage
from citrus_code.cli.preview import MarkdownPreview
from citrus_code.cli.render import Console, markdown
from citrus_code.cli.tool_view import tool_line
from citrus_code.coding.background_shell import SessionShell, ShellJobs
from citrus_code.coding.tools.shell import ShellTool


class ToolViewTest(unittest.TestCase):
    def setUp(self):
        self.console = Console()
        self.buffer = StringIO()
        self.console.rich.file = self.buffer
        self.console.rich.width = 72
        self.call = ToolCall(id="1", name="powershell", arguments={
            "command": "Get-Content docs/README.md\nGet-Content core/AGENTS.md",
            "description": "读取项目文档和开发约定",
        })
        self.result = ToolResultMessage(
            tool_call_id="1", tool_name="powershell", is_error=False, timestamp=1,
            content=[TextContent(text="\n".join(f"content {i}" for i in range(37)))],
        )

    def finish(self):
        self.console.event(ToolExecutionEndEvent(call=self.call, result=ToolRunResult(message=self.result)))
        return self.buffer.getvalue()

    def test_one_row_for_script_and_output(self):
        self.console.event(ToolExecutionStartEvent(call=self.call))
        self.assertEqual(self.console.phase, "工具调用中")
        self.assertEqual(self.buffer.getvalue(), "")
        output = self.finish()
        self.assertEqual(self.console.phase, "思考中")
        self.assertEqual(len(output.splitlines()), 1)
        self.assertIn("读取项目文档和开发约定", output)
        self.assertIn("37 行", output)
        self.assertNotIn("Get-Content", output)
        self.assertNotIn("content 36", output)
        self.assertIn("content 36", self.result.content[0].text)

    def test_busy_line_only_shows_phase_and_total(self):
        with create_pipe_input() as pipe, patch("citrus_code.cli.render.time", autospec=True) as clock:
            preview = MarkdownPreview(self.console, PromptSession(input=pipe, output=DummyOutput()))
            clock.monotonic.return_value = 100
            self.console.begin_turn("检查项目")
            clock.monotonic.return_value = 580
            self.console.event(ToolExecutionStartEvent(call=self.call))
            clock.monotonic.return_value = 583.2
            header = fragment_list_to_text(preview._header())
            with self.console.rich.capture() as capture:
                self.console.rich.print(self.console._live_content())
            for line in (header, capture.get()):
                self.assertRegex(line.strip(), r"^[·∙●]  工具调用中  8m 03s$")
            self.console.event(ToolExecutionStartEvent(call=ToolCall(id="2", name="read", arguments={"path": "a.py"})))
            clock.monotonic.return_value = 585.2
            self.assertNotIn("powershell", self.console.activity)
            self.assertIn("读取项目文档和开发约定", self.finish())
            self.assertNotIn("powershell", self.console.activity)
            self.assertIn("工具调用中", fragment_list_to_text(preview._header()))
            self.console.end_turn()
            self.console.begin_turn(None)
            self.assertNotIn("read", self.console.activity)
            self.console.end_turn()
            preview.close()

    def test_verbose_keeps_command_and_return(self):
        self.console.verbose = True
        self.console.event(ToolExecutionStartEvent(call=self.call))
        output = self.finish()
        self.assertIn("Get-Content core/AGENTS.md", output)
        self.assertIn("content 36", output)

    def test_background_wait_clock_distinguishes_wait_from_total(self):
        with patch("citrus_code.cli.render.time", autospec=True) as clock:
            clock.monotonic.return_value = 100
            self.console.begin_turn("build")
            clock.monotonic.return_value = 1600
            call = ToolCall(id="wait", name="powershell", arguments={"action": "wait", "timeout": 600})
            self.console.event(ToolExecutionStartEvent(call=call))
            clock.monotonic.return_value = 1618
            self.assertIn("等待后台命令  18s / 60s   ·   已用 25m 18s", self.console.activity)
            self.console.end_turn()

    def test_error_shows_reason_and_exit(self):
        self.result.is_error = True
        self.result.content[0].text = "missing file\n" + "trace\n" * 100 + "exit 2"
        output = self.finish()
        self.assertIn("失败", output)
        self.assertIn("missing file", output)
        self.assertIn("exit 2", output)
        self.assertLessEqual(len(output.splitlines()), 6)

    def test_narrow_terminal_keeps_filename_and_timing(self):
        row = tool_line("read", "D:\\项目\\" + "很深的目录\\" * 12 + "README.md", "hello", False, 0.5, 36)
        self.assertLessEqual(cell_len(row.plain), 36)
        self.assertIn("README.md", row.plain)
        self.assertIn("0.5s", row.plain)

    def test_headings_and_logs_align_left(self):
        self.console.rich.print(markdown("# 报告\n\n## 运行情况\n\n~~~text\n1/2\n2/2\n~~~"))
        lines = self.buffer.getvalue().splitlines()
        self.assertIn("报告", lines)
        self.assertIn("运行情况", lines)
        self.assertIn("  1/2", [line.rstrip() for line in lines])


class ShellLabelTest(unittest.IsolatedAsyncioTestCase):
    async def test_description_is_never_executed(self):
        with TemporaryDirectory() as folder:
            tool = SessionShell(ShellTool(Path(folder)), None, ShellJobs(asyncio.Event(), asyncio.Event()))
            self.assertIn("description", tool.get_definition().parameters["properties"])
            with patch.object(ShellTool, "execute") as execute:
                await tool.execute("id", {"command": "echo hello", "description": "显示问候"})
                execute.assert_awaited_once_with("id", {"command": "echo hello", "timeout": 30})
                await tool.execute("explicit", {"command": "echo hello", "timeout": 120})
                execute.assert_awaited_with("explicit", {"command": "echo hello", "timeout": 120})
