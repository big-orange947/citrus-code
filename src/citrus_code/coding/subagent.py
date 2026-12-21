"""Independent research and scoped implementation agents with local sessions."""

from hashlib import sha256
import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ..agent.events import AgentEndEvent, AgentEvent, ToolExecutionEndEvent, ToolExecutionStartEvent, TurnStartEvent
from ..agent.types import ToolExecutionResult
from ..ai.types import AssistantMessage, SystemMessage, TextContent, ToolCall, ToolDefinition
from ..compat import aclosing
from .coding_session import MAX_SUBAGENTS, CodingSession
from .subagent_manager import ChildTask
from .project_context import ProjectContextFile
from .session import SessionManager, SessionMessageEntry
from .tools import create_read_only_tools
from .check_command import CheckCommand
from .workspace import SharedWorkspace

GENERAL_PROMPT = "You are a shared-workspace implementation agent for Citrus Code."
ISOLATED_PROMPT = "You are an isolated Git worktree implementation agent for Citrus Code."


class ExploreArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    task: str = Field(min_length=1, max_length=4000, description="A self-contained investigation and expected result.")


class ExploreBatchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    tasks: list[ExploreArguments] = Field(min_length=2, max_length=MAX_SUBAGENTS, description="Independent investigations, at most five.")


def child_session_path(parent: SessionManager, call_id: str, index: Optional[int] = None) -> Path:
    path = parent.file_path
    if path is None:
        raise ValueError("Subagents require a saved parent session")
    for entry in reversed(parent.get_branch()):
        if isinstance(entry, SessionMessageEntry) and isinstance(entry.message, AssistantMessage):
            if any(isinstance(block, ToolCall) and block.id == call_id for block in entry.message.content):
                parent_key = sha256(parent.header.id.encode("utf-8")).hexdigest()[:24]
                call_key = sha256((entry.id + "\0" + call_id).encode("utf-8")).hexdigest()
                suffix = f"-{index}" if index is not None else ""
                return path.parent / "subagents" / parent_key / (call_key + suffix + ".jsonl")
    raise ValueError("The parent tool call has not been committed")


def completed_child_result(parent: SessionManager, call_id: str, index: Optional[int] = None) -> Optional[str]:
    """Return a committed child answer, never resume or execute the child."""
    path = child_session_path(parent, call_id, index)
    if not path.is_file():
        return None
    child = SessionManager.load(path)
    task = child.current_task()
    if task is None or task[1] != "stop":
        return None
    messages = child.build_context().messages
    prompts = [m.content for m in messages if isinstance(m, SystemMessage) and isinstance(m.content, str)]
    isolated = any(p.startswith(ISOLATED_PROMPT) for p in prompts)
    general = isolated or any(p.startswith(GENERAL_PROMPT) for p in prompts)
    for message in reversed(messages):
        if isinstance(message, AssistantMessage) and message.stop_reason == "stop":
            text = "\n".join(block.text for block in message.content if isinstance(block, TextContent)).strip()
            if text:
                note = ""
                if isolated:
                    patch = path.with_suffix(".patch")
                    if not patch.is_file():
                        return None
                    note = "隔离任务，未自动应用。" + (f"补丁：{patch}" if patch.stat().st_size else "无文件差异")
                return format_child_result(text, path, general=general, note=note)
            return None
    return None


def format_child_result(text: str, path: Path, *, general: bool = False, note: str = "") -> str:
    limit = 12000
    visible = text[:limit]
    if len(text) > limit:
        visible += "\n[Result truncated; the full child session is saved locally.]"
    if note:
        visible += "\n" + note
    label = "Implementation result" if general else "Read-only investigation result"
    return f"{label}:\n{visible}\n\nChild session: {path}"


def split_child_result(text: str) -> tuple[str, Optional[str]]:
    prefix = next((p for p in ("Read-only investigation result:\n", "Implementation result:\n")
                   if text.startswith(p)), None)
    if prefix is None:
        return text, None
    result, marker, path = text[len(prefix):].rpartition("\n\nChild session: ")
    return (result, path) if marker and path else (text, None)


class ExploreTool:
    parallel_safe = True
    name = "explore_agent"
    description = (
        "Delegate a focused, independent code investigation to a read-only subagent. "
        "It has its own context and can read and search local files, but cannot edit files or run shell commands. "
        "Provide a self-contained task with relevant paths and expected findings. The parent waits for "
        "the result; use it when focused research benefits the task, not for trivial work."
    )

    def __init__(self, parent: CodingSession, cwd: Path,
                 context_files: Optional[list[ProjectContextFile]] = None,
                 on_event: Optional[Callable[[str, AgentEvent], Awaitable[None]]] = None) -> None:
        self._parent = parent
        self._cwd = cwd
        self._context_files = list(context_files or [])
        self._on_event = on_event

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(name=self.name, description=self.description, parameters=ExploreArguments.model_json_schema())

    async def execute(self, tool_call_id: str, arguments: dict[str, JsonValue]) -> ToolExecutionResult:
        args = ExploreArguments.model_validate(arguments)
        path = child_session_path(self._parent.session_manager, tool_call_id)
        result = await self._run_child(args.task, path, tool_call_id)
        return ToolExecutionResult(content=[TextContent(text=result)], details={"child_session": str(path)})

    async def _run_child(self, task: str, path: Path, event_id: str, record: Optional[ChildTask] = None) -> str:
        async with self._parent.subagent_slots:
            workspace = self._parent.subagents.workspace
            if record is None or record.worktree is None:
                return await self._execute_child(task, path, event_id, record, workspace)
            tree = record.worktree
            if workspace is None:
                raise PermissionError("隔离任务需要可写工作区")
            try:
                await tree.run(tree.create)
                assert tree.directory is not None
                isolated = SharedWorkspace(tree.directory, list(workspace.names), isolated=True)
                isolated.claim(record.number, record.write_paths)
                return await self._execute_child(task, path, event_id, record, isolated)
            finally:
                record.detach()
                await tree.run(lambda: tree.finish(record.changed_files))

    async def _execute_child(self, task: str, path: Path, event_id: str, record: Optional[ChildTask],
                             workspace: Optional[SharedWorkspace]) -> str:
        cwd = workspace.root if workspace is not None else self._cwd
        manager = SessionManager.create(cwd, path)
        project_instructions = "\n\n".join(
            f"Project instructions from {item.path}:\n{item.content}" for item in self._context_files
        )
        general = record is not None and record.kind == "general"
        if general and record is not None and workspace is not None:
            tools = workspace.tools(record.number, record.changed_files)
            prompt = ISOLATED_PROMPT if record.worktree else GENERAL_PROMPT
            role = (
                f"{prompt} Only edit or write these assigned files or directory trees: "
                f"{json.dumps(record.write_paths, ensure_ascii=False)}. Read existing files with read before changing "
                "them. On conflicts re-read and reconcile; never overwrite other changes. Report changes and checks. "
            )
            if record.worktree:
                role += "Use relative paths in this checkout. Only committed files are available. Return a proposal, not a claim of integration. "
        else:
            tools = create_read_only_tools(cwd)
            role = "You are a read-only research subagent for Citrus Code. Do not modify files. "
        if record is not None and workspace is not None and workspace.can_run:
            tools.append(CheckCommand(cwd))
            role += "Only the fixed checks in run_command are available. "
        child = CodingSession(
            provider=self._parent.provider,
            model=self._parent.model,
            tools=tools,
            session_manager=manager,
            options=self._parent.options,
            system_prompt=(
                role + "Work only on the assigned task. Do not delegate or claim unverified findings. "
                "Your context does not include the parent conversation. Cite relevant paths, explain evidence "
                "and uncertainty, and return a concise result to the parent. "
                f"The working directory is {cwd}.\n\n{project_instructions}"
            ),
        )
        end: Optional[AgentEndEvent] = None
        if record is not None:
            record.attach(child.steer)
        async with aclosing(child.prompt(task)) as stream:
            async for event in stream:
                if record is not None:
                    record.record(event)
                if self._on_event is not None and isinstance(event, (TurnStartEvent, ToolExecutionStartEvent, ToolExecutionEndEvent, AgentEndEvent)):
                    try:
                        await self._on_event(event_id, event)
                    except Exception:
                        # Display failures must not change the child task outcome.
                        pass
                if isinstance(event, AgentEndEvent):
                    end = event
        if end is None or end.reason != "stop":
            reason = end.reason if end is not None else "interrupted"
            raise RuntimeError(f"Subagent did not finish successfully ({reason}); child session: {path}")
        final = next((message for message in reversed(manager.build_context().messages)
                      if isinstance(message, AssistantMessage) and message.stop_reason == "stop"), None)
        text = "\n".join(block.text for block in final.content if isinstance(block, TextContent)).strip() if final else ""
        if not text:
            raise RuntimeError(f"Subagent completed without a final answer; child session: {path}")
        return format_child_result(text, path, general=general)


class AgentArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=4000, description="Self-contained task, relevant paths and expected result.")
    context: Optional[str] = Field(default=None, min_length=1, max_length=4000,
                                   description="Relevant background and constraints. No parent messages are copied.")
    description: Optional[str] = Field(default=None, min_length=1, max_length=80, description="Short task title for the user.")
    subagent_type: Literal["explore", "general"] = "explore"
    write_paths: list[str] = Field(default_factory=list, max_length=32,
                                   description="General only. Project-relative files or directory/** trees.")
    isolation: Literal["shared", "worktree"] = Field(
        default="shared", description="General only. worktree starts at Git HEAD and returns an unapplied patch.")
    background: bool = True


class DelegateTool(ExploreTool):
    name = "agent"
    description = (
        "Call multiple times for up to five concurrent agents. Default background=true returns a start receipt; "
        "keep doing independent work. Results arrive automatically. If waiting is all that remains, end your "
        "turn without claiming completion; the runtime will resume you. Use background=false to wait inline."
    )

    def get_definition(self) -> ToolDefinition:
        schema = AgentArguments.model_json_schema()
        workspace = self._parent.subagents.workspace
        description = "Delegate a read-only investigation. " + self.description
        if workspace is None or not workspace.can_write:
            schema["properties"]["subagent_type"] = {"type": "string", "const": "explore"}
            schema["properties"].pop("write_paths")
            schema["properties"].pop("isolation")
        else:
            description = (
                "Delegate one task. explore investigates; general can edit its explicitly assigned write_paths. "
                "Use disjoint files in shared mode. For independent alternatives, isolation=worktree allows overlapping "
                "paths at committed HEAD, excludes local edits and returns a patch for user review. "
                "No arbitrary shell, nested agents or parent history. "
            ) + self.description
        return ToolDefinition(name=self.name, description=description, parameters=schema)

    async def execute(self, tool_call_id: str, arguments: dict[str, JsonValue]) -> ToolExecutionResult:
        args = AgentArguments.model_validate(arguments)
        manager = self._parent.subagents
        if args.subagent_type == "general":
            if manager.workspace is None or not manager.workspace.can_write:
                raise PermissionError("当前会话仅支持 explore")
            if not args.write_paths:
                raise ValueError("general 必须指定 write_paths，如 ['src/api.py', 'tests/api/**']")
        elif args.write_paths or args.isolation != "shared":
            raise ValueError("explore 不允许声明 write_paths 或使用 worktree")
        path = child_session_path(self._parent.session_manager, tool_call_id)
        title = " ".join((args.description or args.prompt).split())[:80]
        task = args.prompt
        if args.context:
            task += "\n\n委派背景与约束：\n" + args.context
        record = manager.spawn(title, path, args.background,
                               lambda child: self._run_child(task, path, tool_call_id, child),
                               kind=args.subagent_type, write_paths=tuple(args.write_paths), isolation=args.isolation)
        if args.background:
            receipt = json.dumps({"agent_id": record.number, "slot": record.slot, "status": "running",
                                  "source_id": path.stem, "isolation": args.isolation})
            return ToolExecutionResult(content=[TextContent(text=receipt)], details={"agent_id": record.number})
        await manager.join(record.number)
        return ToolExecutionResult(content=[TextContent(text=record.result)], is_error=record.status != "completed",
                                   details={"agent_id": record.number, "child_session": str(path)})


class ExploreBatchTool(ExploreTool):
    name = "explore_agents"
    description = (
        "Run two to five independent read-only subagent investigations in parallel. "
        "Each task must be self-contained; each child has its own context. "
        "The parent waits for all results; use for independent research, not dependent or trivial steps."
    )

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(name=self.name, description=self.description, parameters=ExploreBatchArguments.model_json_schema())

    async def execute(self, tool_call_id: str, arguments: dict[str, JsonValue]) -> ToolExecutionResult:
        args = ExploreBatchArguments.model_validate(arguments)
        paths = [child_session_path(self._parent.session_manager, tool_call_id, index)
                 for index in range(1, len(args.tasks) + 1)]
        outcomes = await asyncio.gather(*(
            self._run_child(task.task, path, f"{tool_call_id}::{index}")
            for index, (task, path) in enumerate(zip(args.tasks, paths), 1)
        ), return_exceptions=True)
        lines = []
        failed = 0
        statuses = []
        for index, (task, outcome) in enumerate(zip(args.tasks, outcomes), 1):
            if isinstance(outcome, BaseException):
                failed += 1
                statuses.append(f"{index} 失败")
                lines.append(f"### 子智能体 {index}：{task.task}\n状态：失败\n{type(outcome).__name__}: {outcome}")
            else:
                statuses.append(f"{index} 完成")
                summary, _ = split_child_result(outcome)
                lines.append(f"### 子智能体 {index}：{task.task}\n状态：完成\n{summary}")
        text = "子任务状态：" + " · ".join(statuses) + "\n\n" + "\n\n".join(lines)
        return ToolExecutionResult(content=[TextContent(text=text)],
                                   details={"child_sessions": [str(path) for path in paths], "failed": failed},
                                   is_error=failed > 0)
