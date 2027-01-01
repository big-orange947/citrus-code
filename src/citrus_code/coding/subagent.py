"""Independent research and scoped implementation agents with local sessions."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ..agent.events import AgentEndEvent, AgentEvent, ToolExecutionEndEvent, ToolExecutionStartEvent, TurnStartEvent
from ..agent.types import ToolExecutionResult
from ..ai.types import AssistantMessage, TextContent, ToolDefinition
from ..compat import aclosing
from .coding_session import MAX_SUBAGENTS as MAX_SUBAGENTS, CodingSession
from .subagent_manager import AgentKind, ChildTask
from .project_context import ProjectContextFile
from .session import SessionManager, SessionMessageEntry
from .session.child_results import (
    ExploreArguments, ExploreBatchArguments, EXECUTOR_PROMPT, GENERAL_PROMPT, ISOLATED_PROMPT,
    child_session_path, completed_child_result as completed_child_result, format_child_result, split_child_result,
)
from .session.checkpoints import ChildRun, FileEffect
from .session.lease import session_lease
from .session.recovery import recover_interrupted_task, recover_pending_tools, pending_children
from .session.types import RuntimeEntry
from .tools import create_read_only_tools
from .check_command import CheckCommand
from .workspace import SharedWorkspace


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
            with session_lease(path):
                return await self._run_leased(task, path, event_id, record)

    async def _run_leased(self, task: str, path: Path, event_id: str, record: Optional[ChildTask]) -> str:
        workspace = self._parent.subagents.workspace
        if record and record.checkpoint and record.checkpoint.session_id and not path.is_file():
            raise ValueError("子会话文件已丢失，拒绝从头重跑")
        if record is None or record.worktree is None:
            return await self._execute_child(task, path, event_id, record, workspace)
        tree = record.worktree
        if workspace is None:
            raise PermissionError("隔离任务需要可写工作区")
        state = record.checkpoint
        if state and state.directory and state.base:
            await tree.run(lambda: tree.resume(Path(state.directory), state.base))
        elif path.exists():
            raise ValueError("原工作树信息缺失，未新建或覆盖工作树")
        else:
            await tree.run(tree.create)
            if state:
                state.directory = str(tree.directory)
                state.base = tree.base
                state.save(path)
        assert tree.directory is not None
        isolated = SharedWorkspace(tree.directory, list(workspace.names), isolated=True)
        isolated.claim(record.number, record.write_paths)
        try:
            return await self._execute_child(task, path, event_id, record, isolated)
        finally:
            record.detach()
            # Never remove a previously occupied checkout when validation failed.
            if not state or not state.resumes or record.validated:
                await tree.run(lambda: tree.finish(record.changed_files))

    async def _execute_child(self, task: str, path: Path, event_id: str, record: Optional[ChildTask],
                             workspace: Optional[SharedWorkspace]) -> str:
        cwd = workspace.root if workspace is not None else self._cwd
        continuation = False
        if record and record.checkpoint and record.checkpoint.resumes and path.exists():
            manager = SessionManager.load(path)
            if record.checkpoint.session_id != manager.header.id:
                raise ValueError("子会话标识不匹配，拒绝接管")
            if Path(manager.header.cwd) != cwd.resolve():
                raise ValueError("子会话工作目录与派发记录不匹配")
            previous = manager.current_task()
            if previous:
                if previous[0] != task or previous[1] not in ("running", "interrupted", "stop"):
                    raise ValueError("任务内容已变化或已停止，未重新执行")
                self._restore_history(record, manager, workspace)
                if previous[1] == "stop":
                    # The process may have died after task_end but before patch export.
                    final = next((m for m in reversed(manager.build_context().messages)
                                  if isinstance(m, AssistantMessage) and m.stop_reason == "stop"), None)
                    answer = "\n".join(b.text for b in final.content if isinstance(b, TextContent)) if final else ""
                    if not answer.strip():
                        raise ValueError("子会话未留下有效答复")
                    record.validated = True
                    return format_child_result(answer, path, general=record.kind != "explore")
                recover_pending_tools(manager)
                recover_interrupted_task(manager)
                continuation = True
        else:
            manager = SessionManager.create(cwd, path)
            if record and record.checkpoint:
                record.checkpoint.session_id = manager.header.id
                record.checkpoint.save(path)
        project_instructions = "\n\n".join(
            f"Project instructions from {item.path}:\n{item.content}" for item in self._context_files
        )
        hooks = None
        if record is not None and record.kind == "executor":
            tools, hooks = self._parent.executor_tools(record.changed_files)
            role = (
                f"{EXECUTOR_PROMPT} Choose commands yourself using the parent's enabled shell tools. "
                "You share the working directory and OS permissions. Only perform the assigned task. "
                "Keep long commands in the foreground of this child. Never launch detached processes. "
                "Check existing artifacts and command receipts before retrying interrupted work. "
                "Use resumable transfers where supported. Verify outputs and report files and side effects. "
            )
        elif record is not None and record.kind == "general" and workspace is not None:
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
        if record is not None and record.kind != "executor" and workspace is not None and workspace.can_run:
            tools.append(CheckCommand(cwd))
            role += "Only the fixed checks in run_command are available. "
        child = CodingSession(
            provider=self._parent.provider,
            model=self._parent.model,
            tools=tools,
            session_manager=manager,
            options=self._parent.options,
            hooks=hooks,
            system_prompt=(
                role + "Work only on the assigned task. Do not delegate or claim unverified findings. "
                "Your context does not include the parent conversation. Cite relevant paths, explain evidence "
                "and uncertainty, and return a concise result to the parent. "
                f"The working directory is {cwd}.\n\n{project_instructions}"
            ),
        )
        end: Optional[AgentEndEvent] = None
        if record is not None:
            record.validated = True
            record.attach(child.steer)
        async with aclosing(child.prompt(None if continuation else task, continuation=continuation)) as stream:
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
        return format_child_result(text, path, general=record is not None and record.kind != "explore")

    @staticmethod
    def _restore_history(record: ChildTask, manager: SessionManager, workspace: Optional[SharedWorkspace]) -> None:
        record.progress = manager.current_progress()
        effects: dict[str, FileEffect] = {}
        prior_writes: set[str] = set()
        for entry in manager.get_branch():
            if isinstance(entry, SessionMessageEntry) and isinstance(entry.message, AssistantMessage):
                record.prior_turns += 1
            if isinstance(entry, RuntimeEntry) and entry.kind == "tool_intent":
                record.tool_calls += 1
                effect = FileEffect.load(record.path, entry)
                if effect:
                    prior = effects.get(effect.path)
                    if prior and prior.expected == effect.before:
                        prior_writes.add(effect.path)
                    effects[effect.path] = effect
        if workspace is None:
            return
        for name, effect in effects.items():
            workspace.check(None if record.kind == "executor" else record.number, workspace.root / name)
            detail, outcome = effect.inspect(workspace.root)
            if outcome == "changed" and record.worktree:
                raise ValueError(f"{detail} 保留原工作树供检查。")
            if outcome == "expected" or (outcome == "before" and name in prior_writes):
                record.changed_files.append(name)
        workspace.mark_changed(tuple(effects))


class AgentArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=4000, description="Self-contained task, relevant paths and expected result.")
    context: Optional[str] = Field(default=None, min_length=1, max_length=4000,
                                   description="Relevant background and constraints. No parent messages are copied.")
    description: Optional[str] = Field(default=None, min_length=1, max_length=80, description="Short task title for the user.")
    subagent_type: AgentKind = "explore"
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

    def __init__(self, parent: CodingSession, cwd: Path,
                 context_files: Optional[list[ProjectContextFile]] = None,
                 on_event: Optional[Callable[[str, AgentEvent], Awaitable[None]]] = None) -> None:
        super().__init__(parent, cwd, context_files, on_event)
        parent.subagents.restore = self.restore

    def restore(self) -> None:
        manager = self._parent.subagents
        for source, (number, call, path) in pending_children(
            self._parent.session_manager, reserve=manager.reserve_number
        ).items():
            try:
                state = ChildRun.load(path)
                if not state or state.number != number or state.status != "running":
                    raise ValueError("缺少匹配的运行记录或任务已结束")
                args = AgentArguments.model_validate(call.arguments)
                self._spawn(args, call.id, path, state)
            except (ValueError, OSError, RuntimeError) as exc:
                manager.report(source, number, "interrupted", f"无法接管，未重跑，请核实：{exc}")
            else:
                manager.report("resume-" + source, number, "resuming",
                               "已接管上次派发的任务，结果稍后交付。请勿重复派发。")

    def get_definition(self) -> ToolDefinition:
        schema = AgentArguments.model_json_schema()
        workspace = self._parent.subagents.workspace
        description = "Use explore for read-only investigation. " + self.description
        if workspace is None or not workspace.can_write:
            schema["properties"]["subagent_type"] = {"type": "string", "const": "explore"}
            schema["properties"].pop("write_paths")
            schema["properties"].pop("isolation")
        else:
            description = (
                "Delegate one task. explore investigates; general can edit its explicitly assigned write_paths. "
                "Use disjoint files in shared mode. For independent alternatives, isolation=worktree allows overlapping "
                "paths at committed HEAD, excludes local edits and returns a patch for user review. "
                "Neither mode can run arbitrary shell commands. No nested agents or parent history. "
            ) + self.description
        if self._parent.executor_shells:
            if workspace is not None and not workspace.can_write:
                schema["properties"]["subagent_type"] = {"type": "string", "enum": ["explore", "executor"]}
            description += (
                " Run a known long command directly via the shell with background=true. "
                "For an independent task requiring command selection and analysis use subagent_type=executor, "
                "background=true. It chooses its own shell commands with the parent's OS permissions. "
                "Shared directory only, no write_paths or worktree. Avoid overlapping side effects."
            )
        elif workspace is not None and workspace.can_write:
            schema["properties"]["subagent_type"]["enum"] = ["explore", "general"]
        return ToolDefinition(name=self.name, description=description, parameters=schema)

    async def execute(self, tool_call_id: str, arguments: dict[str, JsonValue]) -> ToolExecutionResult:
        args = AgentArguments.model_validate(arguments)
        record = self._spawn(args, tool_call_id)
        path = record.path
        if args.background:
            receipt = json.dumps({"agent_id": record.number, "slot": record.slot, "status": "running",
                                  "source_id": path.stem, "isolation": args.isolation})
            return ToolExecutionResult(content=[TextContent(text=receipt)], details={"agent_id": record.number})
        await self._parent.subagents.join(record.number)
        return ToolExecutionResult(content=[TextContent(text=record.result)], is_error=record.status != "completed",
                                   details={"agent_id": record.number, "child_session": str(path)})

    def _spawn(self, args: AgentArguments, tool_call_id: str, path: Optional[Path] = None,
               resume: Optional[ChildRun] = None) -> ChildTask:
        manager = self._parent.subagents
        shells: tuple[str, ...] = ()
        if args.subagent_type == "executor":
            shells = tuple(sorted(self._parent.executor_shells))
            if not shells:
                raise PermissionError("当前会话没有可委派的 Shell 权限")
        if resume and list(shells) != resume.shells:
            raise PermissionError("子任务的 Shell 权限已变化，拒绝接管")
        if args.subagent_type == "general":
            if manager.workspace is None or not manager.workspace.can_write:
                raise PermissionError("当前会话仅支持 explore")
            if not args.write_paths:
                raise ValueError("general 必须指定 write_paths，如 ['src/api.py', 'tests/api/**']")
        elif args.write_paths or args.isolation != "shared":
            raise ValueError(f"{args.subagent_type} 不允许声明 write_paths 或使用 worktree")
        if path is None:
            path = child_session_path(self._parent.session_manager, tool_call_id)
        title = " ".join((args.description or args.prompt).split())[:80]
        task = args.prompt
        if args.context:
            task += "\n\n委派背景与约束：\n" + args.context
        return manager.spawn(title, path, args.background or resume is not None,
                             lambda child: self._run_child(task, path, tool_call_id, child),
                             kind=args.subagent_type, write_paths=tuple(args.write_paths), isolation=args.isolation,
                             durable=True, resume=resume, shells=shells)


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
