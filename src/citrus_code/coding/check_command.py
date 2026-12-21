"""Finite command set for shared workspace agents. Never interpret shell text."""
import asyncio
import sys
import tempfile
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ..agent.types import ToolExecutionResult
from ..ai.types import TextContent, ToolDefinition
from .tools.processes import find_executable, spawn_process, stop_process


class CheckArguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    command: Literal["git status", "git diff", "git diff --cached", "git log", "git ls-files", "python-check"]
    path: Optional[str] = Field(default=None, description="Project-relative .py file, only for python-check.")


class CheckCommand:
    name = "run_command"
    parallel_safe = True
    description = (
        "Run one fixed diagnostic command. Git uses read-only options. python-check compiles one .py file "
        "without importing it. No shell, extra flags, test runners or command chaining. Timeout 30 seconds."
    )

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(name=self.name, description=self.description, parameters=CheckArguments.model_json_schema())

    def _argv(self, args: CheckArguments, cache: str) -> list[str]:
        if args.command == "python-check":
            if not args.path or Path(args.path).anchor:
                raise ValueError("python-check 需要项目内的相对路径")
            target = (self.root / args.path).resolve()
            if not target.is_relative_to(self.root) or target.suffix != ".py" or not target.is_file():
                raise ValueError("只能检查项目内已有的 .py 文件")
            return [sys.executable, "-I", "-S", "-X", f"pycache_prefix={cache}", "-m", "py_compile", str(target)]
        if args.path is not None:
            raise ValueError("Git 查询不接受额外参数")
        git = Path(find_executable("git")).resolve()
        if git.is_relative_to(self.root):
            raise PermissionError("不能使用项目目录内的 Git 可执行文件")
        flags = {
            "git status": ["status", "--short", "--ignore-submodules=all"],
            "git log": ["log", "-10", "--oneline", "--no-show-signature"],
            "git ls-files": ["ls-files"],
            "git diff": ["diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=all"],
            "git diff --cached": ["diff", "--cached", "--no-ext-diff", "--no-textconv", "--ignore-submodules=all"],
        }
        return [str(git), "--no-pager", "--no-optional-locks", "-c", "core.fsmonitor=false", *flags[args.command]]

    async def execute(self, tool_call_id: str, arguments: dict[str, JsonValue]) -> ToolExecutionResult:
        args = CheckArguments.model_validate(arguments)
        with tempfile.TemporaryDirectory(prefix="citrus-check-") as cache, tempfile.TemporaryFile() as output:
            argv = self._argv(args, cache)
            process = await spawn_process(argv, self.root, merge_stderr=True, output=output)
            try:
                code = await asyncio.wait_for(process.wait(), timeout=30)
            except BaseException:
                await stop_process(process)
                await process.wait()
                raise
            output.seek(0)
            data = output.read(51201)
        text = data[:51200].decode("utf-8", errors="replace")
        if len(data) > 51200:
            text += "\n[输出已截断]"
        return ToolExecutionResult(content=[TextContent(text=f"{args.command} · exit {code}\n{text}")],
                                   details={"exit_code": code}, is_error=code != 0)
