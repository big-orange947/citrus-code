from typing import Optional
import asyncio
import time
from pathlib import Path

from collections.abc import AsyncGenerator
from ..compat import aclosing
from ..agent.agent import Agent
from ..agent.hooks import AgentHooks
from ..agent.types import AgentTool, ToolRunResult
from ..ai.provider import Provider
from ..ai.types import (
    ModelOptions,
    ModelSpec,
    SystemMessage,
    Message,
    NotificationMessage,
    ToolCall,
    UserInput,
)
from .session import SessionManager
from .session.manager import CONTINUABLE_TASK_STATES
from .session.checkpoints import evidence_path
from .session.rewind import REWIND_PREFIX, Plan, RewindStore
from .session.shell_effect import ShellJournal
from .background_shell import SessionShell
from .diagnostics import AutoDiagnostics
from .mcp import MCPTool
from .tool_registry import ToolDispatch, ToolRegistry, ToolSearch
from .tools.shell import ShellTool
from .tools.web import WebFetch, WebSearch
from .tools.lsp import LspTool
from .session.recovery import recover_pending_tools, pending_shells
from .worker import Worker
from .subagent_manager import MAX_SUBAGENTS, SubagentManager, child_notification
from .workspace import ProtectedTool, SharedWorkspace, _check_target
from .progress import ProgressTool
from .compaction import CompactionController
from .compaction.recall import ToolResultRecall

from .history import get_pending_tool_calls

from ..agent.events import (
    AgentEvent,
    AgentStartEvent,
    AgentEndEvent,
    AssistantMessageCommittedEvent,
    ContextCompactedEvent,
    MessageAcceptedEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
)

class ExecutorHooks(AgentHooks):
    """Apply the parent's tool policy without injecting its model context."""

    def __init__(self, parent: AgentHooks) -> None:
        self.parent = parent

    async def before_tool(self, call: ToolCall) -> Optional[str]:
        return await self.parent.before_tool(call)

    async def after_tool(self, call: ToolCall, result: ToolRunResult) -> ToolRunResult:
        return await self.parent.after_tool(call, result)


class CodingSession:
    def __init__(
        self,
        provider: Provider,
        model: ModelSpec,
        tools: list[AgentTool],
        session_manager: SessionManager,
        system_prompt: Optional[str] = None,
        options: Optional[ModelOptions] = None,
        max_turns: Optional[int] = None,
        hooks: Optional[AgentHooks] = None,
        auto_compact: bool = True,
        workspace: Optional[SharedWorkspace] = None,
        durable_shells: bool = False,
        defer_mcp: bool = False,
    ) -> None:
        if provider.id != model.provider:
            raise ValueError(
                "The provider does not match the model"
            )

        context = session_manager.build_context()

        if context.provider is not None:
            if (
                context.provider != model.provider
                or context.model_id != model.id
            ):
                raise ValueError(
                    "The selected model does not match "
                    "the model recorded in the session"
                )
        self._provider_id = model.provider
        self._provider = provider
        self._subagent_slots = asyncio.Semaphore(MAX_SUBAGENTS)
        self.subagents = SubagentManager(workspace)
        self.subagents.shells.durable = durable_shells
        self._model_id = model.id
        self._model = model.model_copy(deep=True)
        self._session_tools = [ProgressTool(), ToolResultRecall(session_manager)]
        self._hooks = hooks
        self._defer_mcp = defer_mcp
        self._tools = self._with_session_tools(tools)
        self._options = options
        self._max_turns = max_turns
        self.memory_review = None
        self.compaction = (
            CompactionController(provider, model, session_manager, options)
            if auto_compact else None
        )
        self.agent = Agent(
            provider=provider,
            model=model,
            tools=self._tools,
            options=options,
            max_turns=max_turns,
            hooks=hooks,
            prepare_context=self.compaction.prepare if self.compaction is not None else None,
            background=self.subagents,
        )

        self.session_manager = session_manager
        self.rewind_store: Optional[RewindStore] = None
        if workspace and not workspace.isolated and session_manager.file_path and session_manager.header.version >= 2:
            if Path(session_manager.header.cwd).resolve() == workspace.root:
                self.rewind_store = RewindStore(session_manager, workspace.root, _check_target)
                workspace.rewind = self.rewind_store

        if context.provider is None:
            self.session_manager.append_model_change(
                provider=model.provider,
                model_id=model.id,
            )

        if not context.messages and system_prompt is not None:
            self.session_manager.append_message(
                SystemMessage(
                    content=system_prompt,
                    timestamp=int(time.time() * 1000),
                )
            )

        restored_context = (
            self.session_manager.build_context()
        )

        self.agent.replace_messages(
            restored_context.messages
        )

    @property
    def model(self) -> ModelSpec:
        return self._model.model_copy(deep=True)

    @property
    def provider(self) -> Provider:
        return self._provider

    @property
    def options(self) -> Optional[ModelOptions]:
        return self._options.model_copy(deep=True) if self._options is not None else None

    @property
    def subagent_slots(self) -> asyncio.Semaphore:
        return self._subagent_slots

    @property
    def executor_shells(self) -> dict[str, ShellTool]:
        workspace = self.subagents.workspace
        if workspace is None or workspace.isolated or not workspace.can_run:
            return {}
        shells = {}
        for tool in self._tools:
            if isinstance(tool, SessionShell) and tool.name in workspace.names:
                shells[tool.name] = tool.shell
        return shells

    def executor_tools(self, changed: list[str]) -> tuple[list[AgentTool], Optional[AgentHooks]]:
        workspace = self.subagents.workspace
        shells = self.executor_shells
        if not shells or workspace is None:
            raise PermissionError("当前会话未授权执行命令")
        names = {tool.name for tool in self._tools}
        tools = [t for t in workspace.tools(changed=changed)
                 if t.name in names and t.name not in ("bash", "powershell")]
        for shell in shells.values():
            tools.append(ProtectedTool(shell, workspace))
        return tools, ExecutorHooks(self._hooks) if self._hooks is not None else None

    def _with_session_tools(self, tools: list[AgentTool]) -> list[AgentTool]:
        reserved = {tool.name for tool in self._session_tools}
        for tool in tools:
            if tool.name in reserved:
                raise ValueError(f"{tool.name} is reserved for the session")
        workspace = self.subagents.workspace
        bound: list[AgentTool] = []
        deferred: list[AgentTool] = []
        servers: set[str] = set()
        lsp = next((tool for tool in tools if isinstance(tool, LspTool) and tool.auto_diagnostics), None)
        diagnostics = AutoDiagnostics(lsp, lambda: self._hooks) if lsp else None
        for tool in tools:
            inner = tool.tool if isinstance(tool, ProtectedTool) else tool
            if isinstance(tool, ProtectedTool) and tool.name in ("write", "edit", "apply_patch"):
                tool.diagnostics = diagnostics
            if isinstance(inner, ShellTool):
                owner = tool.workspace if isinstance(tool, ProtectedTool) else workspace
                bound.append(SessionShell(inner, owner, self.subagents.shells))
            elif isinstance(tool, (WebSearch, WebFetch)):
                deferred.append(tool)
            elif self._defer_mcp and isinstance(inner, MCPTool):
                deferred.append(ProtectedTool(inner, workspace) if workspace is not None else tool)
                servers.add(inner.server)
            elif workspace is not None and tool.name.startswith("mcp_"):
                bound.append(ProtectedTool(tool, workspace))
            else:
                bound.append(tool)
        if deferred:
            registry = ToolRegistry(deferred, servers, lambda: self._hooks)
            bound.extend([ToolSearch(registry), ToolDispatch(registry)])
        return bound + self._session_tools

    def replace_tools(self, tools: list[AgentTool]) -> None:
        if self.is_running or self.has_queued_messages():
            raise ValueError("更新工具需要当前任务结束且没有排队消息。")
        new_tools = self._with_session_tools(tools)
        self.agent.replace_tools(new_tools)
        self._tools = new_tools

    def switch_model(
        self, provider: Provider, model: ModelSpec,
        *, options: Optional[ModelOptions] = None, hooks: Optional[AgentHooks] = None,
    ) -> None:
        """Prepare a new runtime, commit the selection, then publish it in memory."""
        if self.is_running or self.has_queued_messages():
            raise ValueError("切换模型需要当前任务结束且没有排队消息；可先 /abort 或 /clear-queue。")
        if provider.id != model.provider:
            raise ValueError("The provider does not match the model")
        context = self.session_manager.build_context()
        if context.messages != self.agent.state.messages or get_pending_tool_calls(context.messages):
            raise ValueError("切换前需要恢复一致且完整的会话上下文。")
        selected_options = options if options is not None else self._options
        selected_hooks = hooks if hooks is not None else self._hooks
        compaction = (CompactionController(provider, model, self.session_manager, selected_options)
                      if self.compaction is not None else None)
        agent = Agent(
            provider=provider, model=model, tools=self._tools,
            options=selected_options, max_turns=self._max_turns, hooks=selected_hooks,
            prepare_context=compaction.prepare if compaction is not None else None,
            background=self.subagents,
        )
        agent.replace_messages(context.messages)
        # A failed append must leave the running provider and model unchanged.
        self.session_manager.append_model_change(model.provider, model.id)
        self.agent, self.compaction = agent, compaction
        self._provider = provider
        self._provider_id, self._model_id = model.provider, model.id
        self._model = model.model_copy(deep=True)
        self._options, self._hooks = selected_options, selected_hooks


    async def prompt(
            self,
            text: Optional[UserInput] = None,
            *, continuation: bool = False,
    ) -> AsyncGenerator[AgentEvent, None]:
        if self.agent.state.is_running:
            raise RuntimeError(
                "The coding session is already running"
            )

        context = self.session_manager.build_context()

        if continuation:
            task = self.session_manager.current_task()
            if task is None or task[1] not in CONTINUABLE_TASK_STATES:
                raise ValueError("Only an interrupted or aborted task can be continued")
        elif text is None:
            raise ValueError("A new task requires user input")

        if get_pending_tool_calls(context.messages):
            raise RuntimeError(
                "The session has unfinished tool calls. "
                "Recover the session before continuing."
            )

        if context.messages != self.agent.state.messages:
            raise RuntimeError(
                "Agent history does not match the session. "
                "Restore the session before continuing."
            )

        expected_leaf_id = self.session_manager.leaf_id
        shell_journals: dict[str, ShellJournal] = {}
        reattach = []
        path = self.session_manager.file_path
        if continuation and path:
            for source, (call, intent) in pending_shells(self.session_manager).items():
                journal = ShellJournal(path, intent.id)
                worker = Worker.find(journal, call.name)
                tool = next((t for t in self._tools if t.name == call.name and isinstance(t, SessionShell)), None)
                if worker and tool and tool.workspace and self.subagents.shells.durable:
                    reattach.append((tool, journal, worker))
                else:
                    notice = NotificationMessage(
                        source_id="resume-" + source, timestamp=int(time.time() * 1000),
                        content=f"后台命令 {source} 未能接管，执行状态未知。",
                    )
                    expected_leaf_id = self.session_manager.append_message(notice)
                    self.agent.state.messages.append(notice)

        stream = self.agent.resume() if text is None else self.agent.prompt(text)

        async with aclosing(stream):
            async for event in stream:
                if(
                    self.session_manager.leaf_id
                    !=expected_leaf_id
                ):
                    raise RuntimeError(
                        "The session branch changed "
                        "while the agent was running"
                    )

                message: Optional[Message] = None
                task_start = False

                if isinstance(event, AgentStartEvent):
                    if continuation:
                        expected_leaf_id = self.session_manager.append_runtime("task_resume")
                    if text is not None:
                        message = self.agent.state.messages[-1]
                        task_start = not continuation

                elif isinstance(
                    event,
                    (
                        MessageAcceptedEvent,
                        AssistantMessageCommittedEvent,
                    ),
                ):
                    message = event.message
                    task_start = isinstance(event, MessageAcceptedEvent) and event.source == "follow_up"

                elif isinstance(
                    event,
                    ToolExecutionEndEvent,
                ):
                    message = event.result.message

                elif isinstance(event, ToolExecutionStartEvent):
                    if self.session_manager.header.version >= 2:
                        expected_leaf_id = self.session_manager.append_runtime(
                            "tool_intent", call_id=event.call.id,
                        )
                        path = self.session_manager.file_path
                        if path is not None and event.call.name in ("write", "edit", "apply_patch", "bash", "powershell"):
                            for tool in self._tools:
                                if tool.name != event.call.name:
                                    continue
                                if isinstance(tool, SessionShell):
                                    journal = ShellJournal(path, expected_leaf_id)
                                    shell_journals[event.call.id] = journal
                                    tool.journal = journal
                                elif isinstance(tool, ProtectedTool):
                                    tool.checkpoint = evidence_path(path, expected_leaf_id)

                elif isinstance(event, AgentEndEvent):
                    if self.session_manager.header.version >= 2:
                        expected_leaf_id = self.session_manager.append_runtime(
                            "task_end", reason="interrupted" if self.subagents.shells.detaching else event.reason,
                        )

                elif isinstance(event, ContextCompactedEvent):
                    if self.compaction is None:
                        raise RuntimeError("Received compaction without a controller")
                    expected_leaf_id = self.compaction.commit(event)

                if message is not None:
                    if task_start and isinstance(event, MessageAcceptedEvent) and self.rewind_store:
                        # The loop admits a follow-up only after a successful stop.
                        self.session_manager.append_runtime("task_end", reason="stop")
                    expected_leaf_id = (
                        self.session_manager.append_message(
                            message, task_start=task_start,
                        )
                    )
                    if task_start and self.rewind_store:
                        self.rewind_store.begin(expected_leaf_id)
                if isinstance(event, ToolExecutionEndEvent):
                    journal = shell_journals.pop(event.call.id, None)
                    if journal and not journal.background:
                        journal.committed()
                    source = event.result.details.get("shell_terminal")
                    if (isinstance(source, str) and event.call.name in ("bash", "powershell")
                            and event.call.arguments.get("task_id") == source):
                        self.subagents.shells.acknowledge(source)
                if isinstance(message, NotificationMessage):
                    self.subagents.shells.acknowledge(message.source_id)
                if isinstance(event, AgentEndEvent):
                    self.subagents.shells.jobs.clear()
                if continuation and isinstance(event, AgentStartEvent):
                    for tool, journal, worker in reattach:
                        await tool.monitor(journal, worker)
                    if self.subagents.restore:
                        self.subagents.restore()

                yield event



    @property
    def is_running(self) -> bool:
        return self.agent.state.is_running

    def abort(self) -> None:
        self.agent.abort()

    def steer(self, text: UserInput) -> None:
        self.agent.steer(text)

    def follow_up(self, text: str) -> None:
        self.agent.follow_up(text)

    def has_queued_messages(self) -> bool:
        return self.agent.has_queued_messages()

    async def apply_agent_patch(self, number: int) -> None:
        if self.is_running or self.has_queued_messages() or self.subagents.pending():
            raise ValueError("请等待所有任务结束后再应用补丁。")
        record = self.subagents.get(number)
        workspace = self.subagents.workspace
        tree = record.worktree
        if tree is None or record.status != "completed" or workspace is None:
            raise ValueError("只能应用成功完成的隔离任务补丁。")
        if self.session_manager.build_context().messages != self.agent.state.messages:
            raise ValueError("会话内容已改变，无法应用补丁。")
        await tree.run(lambda: tree.apply(workspace))
        notice = child_notification(
            record.path.stem, number, "applied",
            f"用户已将隔离补丁应用到主工作目录，未暂存或提交。请重新读取相关文件：{', '.join(tree.files)}",
        )
        try:
            self.session_manager.append_message(notice)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"补丁已应用，但写入会话记录失败，请检查磁盘：{exc}") from exc
        self.agent.state.messages.append(notice)

    def checkout(self, entry_id: str) -> None:
        if self.is_running:
            raise RuntimeError(
                "Cannot switch branches while running"
            )

        if self.has_queued_messages():
            raise RuntimeError(
                "Cannot switch branches while queued messages exist"
            )

        context = (
            self.session_manager.build_context_at(entry_id)
        )

        if (
            context.provider != self._provider_id
            or context.model_id != self._model_id
        ):
            raise ValueError(
                "The target branch uses a different model"
            )

        if not context.messages:
            raise ValueError(
                "Select a branch containing messages"
            )

        if get_pending_tool_calls(context.messages):
            raise ValueError(
                "The target branch has unfinished tool calls"
            )

        self.session_manager.checkout(entry_id)
        if self.rewind_store:
            self.rewind_store.select_branch()

        self.agent.replace_messages(
            context.messages
        )

    def rewind(self, mode: str, number: int = 1) -> Optional[Plan]:
        store = self.rewind_store
        workspace = self.subagents.workspace
        manager = self.session_manager
        if mode not in ("chat", "files", "both"):
            raise ValueError("请选择 files、chat 或 both。")
        if not store or not workspace:
            raise ValueError("当前会话没有可用的检查点。")
        if self.is_running or self.has_queued_messages() or self.subagents.pending() or pending_shells(manager):
            raise ValueError("请等待主任务、子任务和后台命令结束，并清空排队消息后再回退。")
        if manager.build_context().messages != self.agent.state.messages:
            raise ValueError("会话内容已改变，请重新加载。")
        tasks = store.tasks()
        if not 1 <= number <= len(tasks):
            raise ValueError("检查点序号不存在，请用 /rewind 查看。")
        task = tasks[number - 1]
        if mode != "files":
            context = manager.build_context_at(task.parent_id)
            if context.provider != self._provider_id or context.model_id != self._model_id:
                raise ValueError(f"请先切换回 {context.provider}/{context.model_id} 再回退对话。")
            if get_pending_tool_calls(context.messages):
                raise ValueError("目标节点仍有未完成的工具调用，无法回退。")
        plan = None
        if mode != "chat":
            if not workspace.can_write:
                raise ValueError("当前会话没有文件写入权限。")
            plan = store.plan(task)

        def commit() -> None:
            if mode == "files":
                notice = NotificationMessage(
                    source_id=REWIND_PREFIX + task.id, timestamp=int(time.time() * 1000),
                    content="用户已回退受跟踪的文件。之前的编辑和测试结果可能失效，继续工作前请重新读取相关文件。",
                )
                manager.append_message(notice)
            else:
                manager.checkout(task.parent_id)

        if plan is None:
            commit()
        elif plan.targets:
            store.restore(plan, commit)
            workspace.invalidate_restored([item.path for item in plan.targets])
        elif mode == "both":
            commit()
        else:
            return plan
        self.agent.replace_messages(manager.build_context().messages)
        if mode == "files":
            assert manager.leaf_id
            store.begin(manager.leaf_id)
        else:
            store.select_branch()
        if self.compaction:
            self.compaction.last_estimate = None
        return plan

    def recover_pending_tools(self) -> int:
        if self.is_running:
            raise RuntimeError(
                "Cannot recover while running"
            )
        if self.has_queued_messages():
            raise RuntimeError("Cannot recover while queued messages exist")

        context = self.session_manager.build_context()

        if(
            context.provider != self._provider_id
            or context.model_id !=self._model_id
        ):
            raise ValueError(
                "The session model does not match "
                "the current agent"
            )

        count = recover_pending_tools(self.session_manager)

        restored_context = (
            self.session_manager.build_context()
        )

        self.agent.replace_messages(
            restored_context.messages
        )

        return count
