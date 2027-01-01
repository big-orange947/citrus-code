"""Concurrent terminal input and Agent output, with cooperative cancellation."""
from typing import Optional, Union

import asyncio
import json
import os
import signal
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import FrameType

from prompt_toolkit import PromptSession
from prompt_toolkit.application import get_app
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.cursor_shapes import CursorShape
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition, has_completions
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.keys import Keys
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.patch_stdout import patch_stdout
from rich.cells import cell_len
from rich.text import Text

from ..agent.events import AgentEndEvent, AgentStartEvent, ContextCompactedEvent
from ..ai.types import ImageContent, UserInput, UserMessage
from ..compat import aclosing
from ..coding.coding_session import CodingSession
from ..coding.session.manager import CONTINUABLE_TASK_STATES
from ..coding.session.recovery import recover_pending_tools
from ..coding.mcp import MCPManager
from ..coding.skills import SkillManager
from ..coding.memory import MemoryStore, atomic_json, memory_lock, save_memory
from ..agent.types import AgentTool
from .commands import COMMANDS, SlashCommandCompleter, is_agent_input, is_command_input, is_model_input, is_effort_input, is_session_input, is_skill_input
from .models import ModelController
from .model_setup import configure_models
from .clipboard import ImageDraft, read_clipboard
from .output import TerminalOutput
from .render import Console
from .citrus import child_fragments
from .preview import MarkdownPreview
from .resize import install_resize_reflow_fix
from .session_files import SessionOverview, recent_sessions, session_lease
from .theme import PROMPT_STYLE, clean_text, format_context_window


HELP = "命令：\n" + "\n".join(
    f"  {command.usage:<22} {command.description}" for command in COMMANDS
) + """
运行时直接输入普通文字也会作为引导消息排队。
Ctrl+C：运行时停止当前任务，可输入 /continue 继续。空闲时退出。Ctrl+D：退出。
Windows 交互界面中，点击「工作过程」收起整段，点击工具行查看单次调用，Ctrl+O 批量切换，Ctrl+End 回到底部。
Windows 下按 Alt+V 粘贴截图，删除图片标记可取消附件。按 Enter 发送后图片会保存在本地会话中。
回答提问时可点击选项、用 ↑↓ 或序号选择并回车，也可直接输入文字。每题独立计时 150 秒，超时由 Agent 自行决定。
输入 / 自动显示命令；↑↓ 或 Tab 选择，Enter 确认补全，再按 Enter 执行；Esc 关闭列表。
完整命令可直接按 Enter 执行；Alt+Enter 或 Ctrl+J 换行。
/model 先选供应商，再选模型。Esc 返回上一级，列表末尾可添加供应商或模型。
/model reload 重新读取配置。也可直接输入 /model 供应商/模型ID。
/model import 在隐藏输入框粘贴 New API 连接 JSON，确认后获取可用模型。
/model context 查看当前窗口，/model context 128k 设置，/model context auto 取消手动设置。
输入 @ 后可选择 Skill；/skill 和 /mcp 管理扩展。
"""


class PromptInterrupted(Exception):
    """Keep Ctrl+C local to the input task instead of stopping asyncio itself."""


@dataclass(frozen=True)
class RunOutcome:
    exit_code: int
    fatal: bool = False


@dataclass(frozen=True)
class ResumeRequest:
    path: Path
    continue_task: bool = False


async def run_turn(session: CodingSession, console: Console, text: Optional[UserInput] = None,
                   display_text: Optional[str] = None, *, continuation: bool = False) -> RunOutcome:
    end: Optional[AgentEndEvent] = None
    compaction = session.compaction
    if compaction is not None:
        compaction.on_progress = console.compaction_progress
    try:
        if display_text is None:
            display_text = UserMessage(content=text, timestamp=0).display_text if isinstance(text, list) else text
        console.begin_turn(display_text)
        await console.flush_output()
        async with aclosing(session.prompt(text, continuation=continuation)) as stream:
            async for event in stream:
                if isinstance(event, AgentStartEvent):
                    console.set_progress(session.session_manager.current_progress())
                    if continuation:
                        count = sum(1 for job in session.subagents.shells.jobs.values() if job.worker)
                        if count:
                            console.note(f"已接管 {count} 个后台命令，正在核对执行结果。")
                if isinstance(event, AgentEndEvent) and session.subagents.shells.detaching:
                    console.note("后台命令已保留。回到当前目录后输入 /continue 接管。")
                else:
                    console.event(event)
                await console.flush_output()
                if isinstance(event, ContextCompactedEvent) and session.memory_review is not None:
                    session.memory_review.schedule()
                if isinstance(event, AgentEndEvent):
                    end = event
                    if event.reason == "stop" and session.memory_review is not None:
                        session.memory_review.schedule()
        if end is None:
            raise RuntimeError("Agent 事件流结束，但未收到结束事件")
        if end.reason == "aborted":
            if not session.subagents.shells.detaching and session.session_manager.header.version >= 2:
                console.note("输入 /continue 可继续上次任务。")
            return RunOutcome(130)
        return RunOutcome(0 if end.reason == "stop" else 1)
    except Exception as exc:
        console.finish_response()
        console.note(f"[运行失败] {type(exc).__name__}: {exc}")
        console.note("本次 CLI 将退出。请检查会话文件后使用 --resume 重新加载。")
        await console.flush_output()
        return RunOutcome(2, fatal=True)
    finally:
        if compaction is not None:
            compaction.on_progress = None
        console.end_turn()
        console.finish_response()
        await console.flush_output()


@contextmanager
def cancel_on_sigint(session: CodingSession, console: Console) -> Iterator[None]:
    loop = asyncio.get_running_loop()

    def on_signal(signum: int, frame: Optional[FrameType]) -> None:
        loop.call_soon_threadsafe(session.abort)
        loop.call_soon_threadsafe(console.note, "[取消] 正在等待任务收尾……")

    previous = signal.signal(signal.SIGINT, on_signal)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


class InteractiveTerminal:
    def __init__(self, session: CodingSession, console: Console, models: Optional[ModelController] = None,
                 skills: Optional[SkillManager] = None, mcp: Optional[MCPManager] = None,
                 builtin_tools: Optional[list[AgentTool]] = None, restore_transcript: bool = False,
                 continue_after_resume: bool = False) -> None:
        self.session = session
        self.console = console
        self._active: Optional[asyncio.Task[RunOutcome]] = None
        self._models = models
        self._skills = skills
        self._mcp = mcp
        self._builtin_tools = list(builtin_tools or [])
        self._model_menu: Optional[str] = None
        self._model_setup: Optional[str] = None
        self._show_effort_menu = False
        self._show_session_menu = False
        self._recent_sessions: list[SessionOverview] = []
        self._resume_request: Optional[ResumeRequest] = None
        self._restore_transcript = restore_transcript
        self._continue_after_resume = continue_after_resume

    async def _stop_active(self) -> int:
        task = self._active
        if task is None:
            return 0
        if not task.done():
            if self.session.is_running:
                self.session.subagents.shells.detach()
                self.session.abort()
            else:
                # A newly scheduled turn may not have entered Agent.prompt yet.
                task.cancel()
        results = await asyncio.gather(task, return_exceptions=True)
        self._active = None
        result = results[0]
        if isinstance(result, RunOutcome):
            return result.exit_code if result.fatal else 0
        if not isinstance(result, asyncio.CancelledError):
            self.console.note(f"[任务退出失败] {result}")
            await self.console.flush_output()
            return 2
        return 0

    def _session_choices(self) -> Iterator[tuple[str, str]]:
        labels = {"running": "未完成", "interrupted": "已中断", "stop": "已完成",
                  "error": "失败", "aborted": "已取消", "length": "已截断", "max_turns": "轮数上限"}
        for index, item in enumerate(self._recent_sessions, 1):
            title = item.title or "无文字摘要"
            state = "无法读取" if item.error else labels.get(item.task_status, "未记录状态")
            try:
                when = datetime.fromtimestamp(item.path.stat().st_mtime).strftime("%m-%d %H:%M")
            except OSError:
                when = "时间未知"
            yield str(index), clean_text(f"{index}. {title[:28]} · {state} · {when} · {item.path.stem[:6]}")

    def _agent_choices(self, action: str) -> Iterator[tuple[str, FormattedText]]:
        for item in reversed(self.session.subagents.list()):
            if action in ("send", "cancel") and not item.accepts_messages:
                continue
            if action in ("diff", "apply"):
                tree = item.worktree
                if item.status == "running" or tree is None or not tree.digest:
                    continue
                if action == "apply" and (item.status != "completed" or tree.applied):
                    continue
            yield str(item.number), child_fragments(item)

    def _load_recent_sessions(self) -> None:
        path = self.session.session_manager.file_path
        if path is None:
            raise ValueError("当前会话没有关联文件。")
        self._recent_sessions = recent_sessions(path.parent, exclude=path)

    def _request_resume(self, selected: SessionOverview, *, continue_task: bool = False) -> bool:
        if selected.error:
            raise ValueError("最近会话无法读取，请检查会话文件。")
        try:
            with session_lease(selected.path):
                pass
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"无法打开会话：{exc}") from exc
        self._resume_request = ResumeRequest(selected.path, continue_task=continue_task)
        return True

    async def _continue_restored_task(self) -> None:
        task = self.session.session_manager.current_task()
        if task is None or task[1] not in CONTINUABLE_TASK_STATES:
            self.console.note("会话状态已变化，没有需要继续的中断任务。")
            return
        await self._command("/continue")

    def _rewind(self, argument: str) -> None:
        if self._active is not None:
            raise ValueError("请等待当前任务结束后再查看或回退检查点。")
        store = self.session.rewind_store
        if store is None:
            raise ValueError("当前会话不支持检查点。")
        args = argument.split()
        mode = args.pop(0) if args and args[0] in ("files", "chat", "both") else ""
        if args and (len(args) != 1 or not args[0].isdecimal()):
            raise ValueError("用法：/rewind [files|chat|both] [序号]")
        number = int(args[0]) if args else 1
        tasks = store.tasks()
        if not tasks:
            self.console.note("当前分支还没有任务检查点。")
            return
        if not 1 <= number <= len(tasks):
            raise ValueError("检查点序号不存在，请用 /rewind 查看。")
        if mode:
            plan = self.session.rewind(mode, number)
            self.console.set_progress(self.session.session_manager.current_progress())
            lines = []
            if plan is not None:
                lines.append(f"已回退 {len(plan.targets)} 个受跟踪文件。" if plan.targets else "没有需要回退的受跟踪文件。")
                if plan.excluded:
                    lines.append("存在未跟踪路径，请单独检查。")
            if mode != "files":
                lines.append(f"对话已回到第 {number} 项任务开始前，原分支可用 /tree 查看。")
            if mode == "chat":
                lines.append("磁盘文件保持不变。")
            self.console.note("\n".join(lines))
            return
        lines = ["任务检查点  ·  1 为最近任务"]
        for i, entry in enumerate(tasks, 1):
            if i > 8 and i != number:
                continue
            title = " ".join(clean_text(entry.message.display_text).split())[:56]
            when = datetime.fromtimestamp(entry.timestamp / 1000).strftime("%m-%d %H:%M")
            lines.append(f"{'›' if i == number else ' '} {i}  {when}  {title}")
        if len(tasks) > 8:
            lines.append(f"共 {len(tasks)} 项，用 /rewind 序号 查看更早的任务。")
        lines.append(f"\n回到第 {number} 项开始前，包含此后所有任务的受跟踪改动")
        try:
            plan = store.plan(tasks[number - 1])
            if not plan.targets:
                lines.append("  没有待还原文件")
            for target in plan.targets:
                lines.append(f"  {target.status}  {clean_text(target.path.relative_to(store.root).as_posix())}")
            if plan.excluded:
                lines.append("  含未跟踪路径，请单独检查。")
        except (OSError, ValueError, RuntimeError) as exc:
            lines.append(f"无法预览文件：{exc}")
        lines.append("Shell、MCP 和项目外的改动不在回退范围内。")
        lines.append(f"/rewind files {number}  仅文件    /rewind chat {number}  仅对话    /rewind both {number}  两者")
        self.console.note("\n".join(lines))

    async def _command(self, text: str) -> bool:
        command, _, argument = text.partition(" ")
        argument = argument.strip()
        active = self._active is not None
        if command in ("/quit", "/exit"):
            return True
        if command == "/help":
            self.console.note(HELP)
        elif command == "/agents":
            manager = self.session.subagents
            if argument.startswith("send "):
                parts = argument.split(maxsplit=2)
                if len(parts) != 3 or not parts[1].isdecimal():
                    raise ValueError("用法：/agents send 编号 消息")
                number = int(parts[1])
                sequence = manager.send(number, parts[2])
                self.console.note(f"任务 #{number:02d} 的第 {sequence} 条消息已排队。")
            elif argument.startswith("cancel ") and argument[7:].strip().isdecimal():
                await manager.cancel(int(argument[7:].strip()))
            elif argument.startswith(("diff ", "apply ")) and argument.split(" ", 1)[1].strip().isdecimal():
                action, number = argument.split()
                record = manager.get(int(number))
                tree = record.worktree
                if tree is None or record.status == "running" or not tree.digest:
                    raise ValueError("该任务还没有可查看的隔离补丁。")
                try:
                    if action == "diff":
                        data = await asyncio.to_thread(tree.read_patch)
                        self.console.child_diff(data, tree.patch)
                    else:
                        if active:
                            raise ValueError("请等待所有任务结束后再应用补丁。")
                        await self.session.apply_agent_patch(record.number)
                        self.console.note(f"已将任务 #{record.number:02d} 的补丁应用到工作目录，未暂存或提交。")
                except OSError as exc:
                    raise ValueError(f"补丁操作失败：{exc}") from exc
            else:
                raise ValueError("用法：/agents send 编号 消息、cancel 编号、diff 编号或 apply 编号")
        elif command == "/memory":
            memory = MemoryStore(Path(self.session.session_manager.header.cwd))
            action, _, candidate_id = argument.partition(" ")
            candidate_id = candidate_id.strip()
            if action in ("", "list"):
                self.console.note("本地记忆目录：\n" + "\n".join(str(p) for p in memory.roots)
                                  + "\n磁盘摘要（旧会话使用原快照）：\n" + (memory.snapshot() or "目前没有记忆摘要。")
                                  + "\n输入 /memory pending 查看待确认候选。")
            elif action == "review":
                if self.session.memory_review is None:
                    raise ValueError("当前模式没有启用记忆抽取。")
                self.session.memory_review.schedule()
                self.console.note("已在后台启动记忆抽取；完成后用 /memory pending 查看。")
            elif action in ("pending", "approve", "reject"):
                directory = self.session.session_manager.file_path.parent
                found = []
                for path in directory.glob("*.memory.json"):
                    try:
                        data = json.loads(path.read_text(encoding="utf-8"))
                        found.extend((path, data, item) for item in data.get("candidates", [])
                                     if item.get("status") == "pending")
                    except (OSError, ValueError, AttributeError):
                        continue
                if action == "pending":
                    lines = [f"{item['id']} · {item['scope']} · {item['content']} · 来源 {item['session_id']}/{item['source_entry']}"
                             for _, _, item in found]
                    error = self.session.memory_review.last_error if self.session.memory_review is not None else ""
                    self.console.note("待确认记忆：\n" + ("\n".join(lines) if lines else "无")
                                      + ("\n上次抽取失败，可用 /memory review 重试：" + error if error else ""))
                else:
                    if active:
                        raise ValueError("请等待任务结束后管理记忆候选。")
                    matches = [(path, data, item) for path, data, item in found if item.get("id") == candidate_id]
                    if len(matches) != 1:
                        raise ValueError("候选 ID 不存在或不唯一，请用 /memory pending 查看。")
                    path, _, _ = matches[0]
                    with memory_lock(path.parent):
                        data = json.loads(path.read_text(encoding="utf-8"))
                        item = next((entry for entry in data["candidates"] if entry["id"] == candidate_id and entry["status"] == "pending"), None)
                        if item is None:
                            raise ValueError("候选已变化，请重新查看。")
                        if action == "approve":
                            save_memory(memory, item["scope"], item["content"], item["session_id"], item["source_entry"])
                        item["status"] = "approved" if action == "approve" else "rejected"
                        atomic_json(path, data)
                    self.console.note("记忆已保存；新会话加载更新后的摘要。" if action == "approve" else "已拒绝候选记忆。")
            else:
                raise ValueError("用法：/memory [pending|approve ID|reject ID|review]")
        elif command == "/skill":
            if self._skills is None:
                raise ValueError("当前入口没有配置 Skill。")
            action, _, name = argument.partition(" ")
            name = name.strip()
            if action in ("", "list"):
                lines = ["Skill："]
                for skill in self._skills.skills.values():
                    state = "已禁用" if skill.name in self._skills.preferences.disabled_skills else "已启用"
                    lines.append(f"  @{skill.name} · {state} · {skill.description} · {skill.path}")
                lines.extend(self._skills.diagnostics)
                self.console.note("\n".join(lines) if len(lines) > 1 else "没有发现 Skill。")
            elif action == "reload":
                if active:
                    raise ValueError("请等待任务结束后重新加载 Skill。")
                self._skills.reload()
                self.console.note(f"已重新加载 Skill：{len(self._skills.skills)} 个。")
            elif action in ("enable", "disable"):
                if active:
                    raise ValueError("请等待任务结束后管理 Skill。")
                if name not in self._skills.skills:
                    raise ValueError("Skill 不存在，请用 /skill 查看。")
                self._skills.preferences.set_enabled("skill", name, action == "enable")
                self.console.note(f"Skill {name} 已{'启用' if action == 'enable' else '禁用'}。")
            elif action in ("add", "remove"):
                if active:
                    raise ValueError("请等待任务结束后管理 Skill。")
                if not name:
                    raise ValueError(f"用法：/skill {action} <目录或 SKILL.md 路径>")
                value = name[1:-1] if len(name) >= 2 and name[0] == name[-1] and name[0] in ("'", '"') else name
                path = Path(value).expanduser()
                if not path.is_absolute():
                    path = self._skills.cwd / path
                self._skills.preferences.set_skill_path(path, action == "add")
                self._skills.reload()
                self.console.note(f"Skill 路径已{'添加' if action == 'add' else '移除'}；文件不会被删除。")
            else:
                raise ValueError("用法：/skill [list|reload|enable 名称|disable 名称|add 路径|remove 路径]")
        elif command == "/mcp":
            if self._mcp is None:
                raise ValueError("当前入口没有配置 MCP。")
            action, _, rest = argument.partition(" ")
            rest = rest.strip()
            if action in ("", "list"):
                lines = []
                for name in self._mcp.servers:
                    lines.append(f"  {name} · {self._mcp.status.get(name, '未连接')}")
                    lines.extend(f"    {tool.name}" for tool in self._mcp.tools if getattr(tool, "server", None) == name)
                self.console.note("MCP 服务：\n" + "\n".join(lines) if lines else "没有配置 MCP 服务。")
            elif action == "config":
                self.console.note("MCP 配置路径：\n" + "\n".join(str(path) for path in self._mcp.paths))
            elif action in ("reload", "enable", "disable", "add", "remove"):
                if active or self.session.has_queued_messages():
                    raise ValueError("管理 MCP 需要任务结束且没有排队消息。")
                if self._mcp.read_only and action in ("enable", "add"):
                    raise ValueError("只读工具模式不加载 MCP，请使用普通工具模式启动。")
                if action in ("enable", "disable"):
                    if rest not in self._mcp.servers:
                        raise ValueError("MCP 服务不存在，请用 /mcp 查看。")
                    if action == "enable" and not self._mcp.servers[rest].enabled:
                        raise ValueError("配置中 enabled 为 false，请先编辑配置文件。")
                    self._mcp.preferences.set_enabled("mcp", rest, action == "enable")
                elif action == "add":
                    name, _, url = rest.partition(" ")
                    if not name or not url.strip():
                        raise ValueError("用法：/mcp add <名称> <HTTP地址>")
                    self._mcp.edit_project_server(name, url.strip())
                    self._mcp.preferences.set_enabled("mcp", name, True)
                elif action == "remove":
                    self._mcp.edit_project_server(rest, None)
                await self._mcp.refresh()
                self.session.replace_tools(self._builtin_tools + self._mcp.tools)
                self.console.note("MCP 已更新：\n" + "\n".join(
                    f"  {name} · {status}" for name, status in self._mcp.status.items()
                ))
            else:
                raise ValueError("用法：/mcp [list|reload|config|enable 名称|disable 名称|add 名称 URL|remove 名称]")
        elif command == "/model":
            if self._models is None:
                raise ValueError("当前入口没有配置模型选择器。")
            if argument in ("", "reload") or (argument.count("/") == 1 and argument.endswith("/")):
                self._models.reload()
                if argument.endswith("/") and not any(self._models.choices(argument, self.session.model)):
                    raise ValueError("供应商不存在，请用 /model 查看。")
                self._model_menu = argument if argument.endswith("/") else ""
            elif argument == "context" or argument.startswith("context "):
                value = argument.partition(" ")[2].strip()
                if value:
                    if active:
                        raise ValueError("请等待当前任务结束后再设置上下文窗口。")
                    model = self._models.set_window(value, self.session)
                    self.console.set_model(model, self._models.options(model).max_output_tokens)
                window = self.console.context_window
                self.console.note(f"上下文 {window:,} tokens · {self.console.window_source} · "
                                  f"自动压缩阈值 {int(window * 0.6):,}\n/model context 128k 设置，/model context auto 恢复自动。")
            elif argument in ("+", "+newapi", "import") or argument.startswith("+/"):
                if active or self.session.has_queued_messages():
                    raise ValueError("请在任务结束且没有排队消息时添加供应商和模型。")
                self._model_setup = "+newapi" if argument in ("+newapi", "import") else argument.partition("/")[2]
            else:
                if active:
                    raise ValueError("请等待当前任务结束，或先用 /abort 取消，再切换模型。")
                model = self._models.select(argument, self.session)
                self.console.set_model(model, self._models.options(model).max_output_tokens)
                self.console.note(f"已切换到 {model.provider}/{model.id}，继续沿用当前对话。")
        elif command == "/effort":
            if self._models is None or self._models.effort_for(self.session.model) is None:
                raise ValueError("当前模型尚未适配思考强度设置。")
            if active or self.session.has_queued_messages():
                raise ValueError("请等待当前任务结束并清空排队消息后再切换思考强度。")
            if not argument:
                self._show_effort_menu = True
            else:
                self._models.set_effort(self.session.model, argument.lower())
                self.console.note(f"思考强度已设为 {self._models.effort}。")
        elif command == "/abort":
            self.session.abort()
            self.console.note("[取消] 正在等待任务收尾……" if active else "当前没有运行中的任务。")
        elif command == "/status":
            self.console.status(self.session)
            task = self.session.session_manager.current_task()
            if task is not None:
                labels = {"running": "进行中", "stop": "已完成", "length": "输出截断",
                          "error": "失败", "aborted": "已取消", "max_turns": "达到轮数上限",
                          "interrupted": "中断"}
                self.console.note(f"最近任务：{task[0]}\n任务状态：{labels.get(task[1], task[1])}")
        elif command == "/history":
            self.console.history(self.session)
        elif command == "/rewind":
            try:
                self._rewind(argument)
            except (OSError, RuntimeError) as exc:
                raise ValueError(f"检查点操作失败：{exc}") from exc
        elif command == "/sessions":
            if active or self.session.has_queued_messages():
                raise ValueError("恢复会话需要当前任务结束且没有排队消息。")
            self._load_recent_sessions()
            if not self._recent_sessions:
                self.console.note("没有其他最近会话。")
            else:
                return self._request_resume(self._recent_sessions[0])
        elif command == "/resume":
            if active or self.session.has_queued_messages():
                raise ValueError("切换会话需要当前任务结束且没有排队消息。")
            if not argument:
                self._load_recent_sessions()
                if not self._recent_sessions:
                    raise ValueError("没有其他最近会话。")
                self._show_session_menu = True
                return False
            if not argument.isdigit() or not 1 <= int(argument) <= len(self._recent_sessions):
                raise ValueError("请先输入 /resume 查看会话列表。")
            return self._request_resume(self._recent_sessions[int(argument) - 1])
        elif command == "/continue":
            if active or self.session.has_queued_messages():
                raise ValueError("继续任务需要当前任务结束且没有排队消息。")
            task = self.session.session_manager.current_task()
            if task is not None and task[1] not in CONTINUABLE_TASK_STATES:
                self.console.note("当前会话没有可继续的中断任务。")
                return False
            if task is None:
                self._load_recent_sessions()
                if not self._recent_sessions or not self._recent_sessions[0].can_continue:
                    self.console.note("最近没有可继续的中断任务。")
                    return False
                return self._request_resume(self._recent_sessions[0], continue_task=True)
            self._active = asyncio.create_task(run_turn(self.session, self.console, continuation=True))
        elif command == "/tree":
            self.console.tree(self.session)
        elif command in ("/steer", "/follow"):
            if not active:
                raise ValueError("当前没有运行中的任务，请直接输入新问题。")
            if not argument:
                raise ValueError(f"用法：{command} <消息>")
            if command == "/steer":
                self.session.steer(self._skills.expand_mentions(argument) if self._skills else argument)
            else:
                self.session.follow_up(self._skills.expand_mentions(argument) if self._skills else argument)
            self.console.note("[已排队] 消息将在运行时接纳后保存。")
        elif command == "/clear-queue":
            self.session.agent.clear_all_queues()
            self.console.note("已清空尚未接纳的排队消息。")
        elif command == "/checkout":
            if not argument:
                raise ValueError("用法：/checkout <节点ID或唯一前缀>")
            candidates = [
                entry.id for entry in self.session.session_manager.get_entries()
                if entry.id.startswith(argument)
            ]
            if len(candidates) != 1:
                raise ValueError("节点不存在或前缀不唯一，请用 /tree 查看。")
            self.session.checkout(candidates[0])
            self.console.set_progress(self.session.session_manager.current_progress())
            self.console.note(f"已切换到 {candidates[0]}。项目文件仍保持当前磁盘状态。")
        elif command == "/recover":
            if active or self.session.has_queued_messages():
                raise ValueError("恢复需要空闲且没有排队消息。")
            count = recover_pending_tools(self.session.session_manager)
            self.session.agent.replace_messages(
                self.session.session_manager.build_context().messages
            )
            self.console.note(f"已补齐 {count} 条工具恢复说明，请检查具体状态。")
        else:
            raise ValueError("未知命令。输入 /help 查看帮助。")
        return False

    def _toolbar(self, width: int = 120, output: Optional[TerminalOutput] = None) -> FormattedText:
        active = self._active is not None
        estimate = self.session.compaction.last_estimate if self.session.compaction is not None else None
        window = format_context_window(self.console.context_window)
        usage = f"{estimate / 1000:.1f}k" if estimate is not None else "--"
        context = f"上下文 {usage} / {window}"
        effort = self._models.effort_for(self.session.model) if self._models is not None else None
        model = Text(" ".join(clean_text(self.console.model_display_name).split()))
        model.truncate(max(1, width - (17 if effort else 2)), overflow="ellipsis")
        parts = FormattedText([("class:status.model", " " + model.plain)])
        used = 1 + model.cell_len
        if effort and used + 12 + len(effort) <= width:
            parts.extend([("class:status.dim", "   "), (f"class:effort.{effort}", f"effort · {effort}")])
            used += 12 + len(effort)
        hints = []
        work_hint = ""
        if output and output.scrolled:
            hints.append("Ctrl+End 回到底部")
        live = self.console.is_busy
        if output and output.managed_screen and not self.console.verbose and (live or output.latest_work):
            collapsed = output.work_collapsed if live else not output.latest_work.expanded
            work_hint = "展开过程" if collapsed else "收起过程"
            hints.append(work_hint)
        if output and output.has_tools:
            hints.append("Ctrl+O 折叠" if output.expanded else "Ctrl+O 展开")
        hints.append("Ctrl+C 取消" if active else "/ 命令")
        details = []
        if self.session.has_queued_messages():
            details.append(("class:status.busy", "有排队消息"))
        details.append(("class:status.dim", context))
        if self.console.cache_hit_rate is not None:
            details.append(("class:status.dim", f"缓存命中率 {self.console.cache_hit_rate:.1%}"))
        right = hints[0] if used + cell_len(hints[0]) + 4 <= width else ""
        for style, value in details:
            if used + 3 + cell_len(value) + cell_len(right) + 4 <= width:
                parts.append((style, "   " + value))
                used += 3 + cell_len(value)
        for hint in hints[1:]:
            if used + cell_len(right) + cell_len(hint) + 7 <= width:
                right += "   " + hint
        if right:
            before, action, after = right.partition(work_hint) if work_hint else (right, "", "")
            parts.append(("class:status.dim", " " * (width - used - cell_len(right) - 1) + before))
            if action and output:
                def click_work(event: MouseEvent):
                    if (event.event_type == MouseEventType.MOUSE_DOWN and event.button == MouseButton.LEFT
                            and not event.modifiers):
                        output.toggle_latest_work(active=live)
                        return None
                    return NotImplemented

                parts.append(("class:status.work", action, click_work))
                parts.append(("class:status.dim", after))
        progress = self.console.progress
        if progress is not None:
            done = sum(step.status == "completed" for step in progress.steps)
            current = next((step.description for step in progress.steps if step.status == "in_progress"), None)
            blocked = next((step.description for step in progress.steps if step.status == "blocked"), None)
            detail = current or blocked or ("全部完成" if done == len(progress.steps) else "等待下一步")
            if done < len(progress.steps) or active:
                line = Text(f" {done}/{len(progress.steps)}  " + " ".join(clean_text(detail).split()))
                line.truncate(max(1, width - 1), overflow="ellipsis")
                parts.append(("class:status.error" if blocked and not current else "class:status.dim", "\n" + line.plain))
        return parts

    async def run(self) -> Union[int, ResumeRequest]:
        bindings = KeyBindings()
        output = None
        draft = ImageDraft()
        pasting = False
        questions = self.console.questions

        @bindings.add("up", filter=Condition(lambda: questions.active and not get_app().current_buffer.text))
        def previous_choice(event: KeyPressEvent) -> None:
            questions.move(-1)

        @bindings.add("down", filter=Condition(lambda: questions.active and not get_app().current_buffer.text))
        def next_choice(event: KeyPressEvent) -> None:
            questions.move(1)

        @bindings.add("escape", "v", filter=Condition(lambda: os.name == "nt" and self._model_setup is None))
        @bindings.add("c-v", filter=Condition(lambda: os.name == "nt"))
        async def paste(event: KeyPressEvent) -> None:
            nonlocal pasting
            if pasting:
                return
            pasting = True
            buffer = event.current_buffer
            position = buffer.cursor_position
            question = questions.current
            try:
                item = await asyncio.to_thread(read_clipboard, len(event.key_sequence) == 1)
                if event.app.is_done or questions.current is not question:
                    return
                if isinstance(item, ImageContent):
                    if questions.active:
                        raise ValueError("请用文字回答问题。")
                    if not self.session.model.supports_images:
                        raise ValueError("当前模型未启用图片输入，请用 /model 切换到支持图片的模型。")
                    if self._model_setup is not None or buffer.text.lstrip().startswith("/"):
                        raise ValueError("请在普通消息中粘贴图片。")
                    item = draft.add(item, buffer.text)
                cursor = buffer.cursor_position
                buffer.cursor_position = min(position, len(buffer.text))
                buffer.insert_text(item)
                if cursor > position:
                    buffer.cursor_position = cursor + len(item)
            except ValueError as exc:
                self.console.dismiss_welcome()
                self.console.note(str(exc))
                await self.console.flush_output()
            finally:
                pasting = False

        @bindings.add("c-h", filter=Condition(lambda: any(
            get_app().current_buffer.document.text_before_cursor.endswith(marker) for marker in draft.images
        )))
        def remove_image(event: KeyPressEvent) -> None:
            buffer = event.current_buffer
            marker = next(key for key in draft.images if buffer.document.text_before_cursor.endswith(key))
            buffer.delete_before_cursor(len(marker))

        @bindings.add("c-o", filter=Condition(lambda: output is not None and output.has_tools))
        def toggle_tools(event: KeyPressEvent) -> None:
            output.toggle_tools()

        @bindings.add("c-end", filter=Condition(lambda: output is not None and output.scrolled))
        def jump_to_bottom(event: KeyPressEvent) -> None:
            output.scroll(len(output.transcript_lines()))

        @bindings.add("pageup", filter=Condition(lambda: output is not None and output.managed_screen))
        def scroll_up(event: KeyPressEvent) -> None:
            if output is not None and output.managed_screen:
                output.scroll(-max(1, event.app.output.get_size().rows - 6))

        @bindings.add("pagedown", filter=Condition(lambda: output is not None and output.managed_screen))
        def scroll_down(event: KeyPressEvent) -> None:
            if output is not None and output.managed_screen:
                output.scroll(max(1, event.app.output.get_size().rows - 6))

        @Condition
        def model_highlighted() -> bool:
            state = get_app().current_buffer.complete_state
            return bool(state and state.current_completion and is_model_input(state.original_document))

        @bindings.add(Keys.Any, filter=model_highlighted)
        def filter_models(event: KeyPressEvent) -> None:
            # A highlighted completion is previewed in the buffer. Search the original tier.
            buffer = event.current_buffer
            buffer.cancel_completion()
            buffer.insert_text(event.data)

        @bindings.add("enter")
        def submit(event: KeyPressEvent) -> None:
            buffer = event.current_buffer
            if pasting:
                event.app.output.bell()
                return
            if self._model_setup is not None:
                buffer.validate_and_handle()
                return
            if "newapi_channel_conn" in buffer.text.replace(r"\_", "_") and '"key"' in buffer.text:
                buffer.reset()
                self.console.dismiss_welcome()
                self.console.note("检测到中转站连接信息，已阻止发送。请用 /model import 在隐藏输入框中粘贴。")
                event.app.create_background_task(self.console.flush_output())
                return
            if questions.active and buffer.text.strip() not in ("/abort", "/exit", "/quit"):
                if not questions.submit(buffer.text):
                    event.app.output.bell()
                return
            if buffer.complete_state and is_model_input(buffer.complete_state.original_document):
                state = buffer.complete_state
                typed = buffer.text[len("/model "):]
                if (state.current_completion is None and state.completions
                        and not any(option.text == typed for option in state.completions)):
                    buffer.apply_completion(state.completions[0])
                buffer.complete_state = None
                buffer.validate_and_handle()
                return
            if buffer.text == "/model":
                buffer.complete_state = None
                buffer.validate_and_handle()
                return
            if buffer.complete_state is not None:
                completion = buffer.complete_state.current_completion
                if completion is not None:
                    buffer.complete_state = None
                    if (is_model_input(buffer.document) or is_effort_input(buffer.document)
                            or is_session_input(buffer.document) or is_agent_input(buffer.document)):
                        buffer.validate_and_handle()
                        return
                    if any(command.name == completion.text and command.argument for command in COMMANDS):
                        buffer.insert_text(" ")
                    return
                elif buffer.complete_state.completions:
                    completion = buffer.complete_state.completions[0]
                    if buffer.text != completion.text:
                        buffer.apply_completion(completion)
                        if any(command.name == completion.text and command.argument for command in COMMANDS):
                            buffer.insert_text(" ")
                        return
                    buffer.complete_state = None
                if completion is not None and any(
                    command.name == completion.text and command.argument for command in COMMANDS
                ):
                    buffer.insert_text(" ")
                    return
            buffer.validate_and_handle()

        @bindings.add("escape", filter=has_completions)
        @bindings.add("escape", eager=True, filter=Condition(
            lambda: self._model_setup is not None or is_model_input(get_app().current_buffer.document)
        ))
        def dismiss_completions(event: KeyPressEvent) -> None:
            if self._model_setup is not None:
                event.app.exit(exception=PromptInterrupted())
                return
            buffer = event.current_buffer
            buffer.cancel_completion()
            if is_model_input(buffer.document):
                if "/" in buffer.text[len("/model "):]:
                    buffer.set_document(Document("/model "))
                    buffer.start_completion(select_first=True)
                else:
                    buffer.set_document(Document(""))

        @bindings.add("escape", "enter")
        @bindings.add("c-j")
        def newline(event: KeyPressEvent) -> None:
            event.current_buffer.insert_text("\n")

        prompt = PromptSession[str](
            message=FormattedText([("class:prompt", " ›  ")]),
            interrupt_exception=PromptInterrupted,
            completer=SlashCommandCompleter(
                models=(lambda prefix: self._models.choices(prefix, self.session.model)) if self._models else None,
                skills=(lambda: ((skill.name, skill.description) for skill in self._skills.enabled())) if self._skills is not None else None,
                sessions=lambda: self._session_choices(),
                agents=self._agent_choices,
            ),
            complete_while_typing=Condition(lambda: not questions.active and (
                is_command_input(get_app().current_buffer.document) or is_skill_input(get_app().current_buffer.document)
            )),
            multiline=True,
            prompt_continuation="    ",
            show_frame=False,
            cursor=CursorShape.BLOCK,
            mouse_support=Condition(lambda: os.name == "nt"),
            style=PROMPT_STYLE,
            color_depth=ColorDepth.DEPTH_1_BIT if "NO_COLOR" in os.environ else None,
            key_bindings=bindings,
            auto_suggest=AutoSuggestFromHistory(),
            bottom_toolbar=lambda: self._toolbar(get_app().output.get_size().columns - 1, output),
            placeholder=FormattedText([("class:placeholder", "描述任务，或输入 / 查看命令")]),
            reserve_space_for_menu=0,
            refresh_interval=0.12,
            erase_when_done=True,
        )
        prompt.app.min_redraw_interval = 0.08
        prompt.app.terminal_size_polling_interval = 0.12
        original_output = self.console.rich.file
        output = TerminalOutput(original_output, prompt, managed_screen=os.name == "nt")
        if output.managed_screen:
            self.console.rich.width_provider = lambda: max(1, prompt.app.output.get_size().columns - 2)
        preview = MarkdownPreview(self.console, prompt, output)
        install_resize_reflow_fix(prompt.app)
        self.console.rich.file = output
        self.console.set_output_flush(output.drain)
        reader: Optional[asyncio.Task[str]] = None
        with patch_stdout(raw=True):
            try:
                if self._restore_transcript:
                    self.console.dismiss_welcome()
                    self.console.set_progress(self.session.session_manager.current_progress())
                    self.console.restore_last_turn(self.session)
                    task = self.session.session_manager.current_task()
                    if task is not None and task[1] in CONTINUABLE_TASK_STATES and not self._continue_after_resume:
                        state = "上次任务已手动停止" if task[1] == "aborted" else "任务已中断"
                        self.console.note(f"{state}，输入 /continue 继续，或直接输入新指令。")
                    await self.console.flush_output()
                    if self._continue_after_resume:
                        await self._continue_restored_task()
                        await self.console.flush_output()
                while True:
                    if reader is None:
                        # Keep the resizable welcome page out of the terminal's
                        # scrollback. Switch buffers only between prompt runs,
                        # after the renderer has restored the previous screen.
                        welcome_screen = self.console.shows_welcome or output.managed_screen
                        prompt.app.full_screen = welcome_screen
                        prompt.app.renderer.full_screen = welcome_screen
                        if self._model_setup is not None and self._models:
                            try:
                                provider = await configure_models(prompt, self._models, self._model_setup)
                                self._models.reload()
                                self._model_menu = provider + "/"
                                total = len(self._models.settings.providers[provider].models)
                                self.console.note(f"{provider} · {total} 个模型，配置已保存。请选择模型。")
                            except (PromptInterrupted, EOFError):
                                self.console.note("已取消添加。")
                            except (ValueError, OSError) as exc:
                                self.console.note(f"[提示] {exc}")
                            finally:
                                self._model_setup = None
                            await self.console.flush_output()
                        if self._model_menu is not None:
                            menu_text = "/model " + self._model_menu
                            self._model_menu = None
                            def open_model_menu() -> None:
                                prompt.default_buffer.set_document(Document(menu_text))
                                prompt.default_buffer.start_completion(select_first=True)
                            reader = asyncio.create_task(prompt.prompt_async(pre_run=open_model_menu))
                        elif self._show_effort_menu:
                            self._show_effort_menu = False
                            def open_effort_menu() -> None:
                                prompt.default_buffer.set_document(Document("/effort ", cursor_position=8))
                                prompt.default_buffer.start_completion(select_first=True)
                            reader = asyncio.create_task(prompt.prompt_async(pre_run=open_effort_menu))
                        elif self._show_session_menu:
                            self._show_session_menu = False
                            def open_session_menu() -> None:
                                prompt.default_buffer.set_document(Document("/resume ", cursor_position=8))
                                prompt.default_buffer.start_completion(select_first=True)
                            reader = asyncio.create_task(prompt.prompt_async(pre_run=open_session_menu))
                        else:
                            reader = asyncio.create_task(prompt.prompt_async())
                    waiting: set[Union[asyncio.Task[str], asyncio.Task[RunOutcome]]] = {reader}
                    if self._active is not None:
                        waiting.add(self._active)
                    done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)

                    if self._active is not None and self._active in done:
                        outcome = self._active.result()
                        self._active = None
                        prompt.app.invalidate()
                        if outcome.fatal:
                            return outcome.exit_code

                    if reader not in done:
                        continue
                    completed_reader = reader
                    reader = None
                    try:
                        text = completed_reader.result().strip()
                    except PromptInterrupted:
                        draft = ImageDraft()
                        if self._active is None:
                            return 0
                        self.session.abort()
                        self.console.note("[取消] 正在等待任务收尾……")
                        await self.console.flush_output()
                        continue
                    except EOFError:
                        return await self._stop_active()

                    attachments, draft = draft, ImageDraft()
                    if not text:
                        continue
                    self.console.dismiss_welcome()
                    if text.startswith("/"):
                        try:
                            if any(marker in text for marker in attachments.images):
                                raise ValueError("图片只能随普通消息发送，请重新粘贴。")
                            if await self._command(text):
                                result = await self._stop_active()
                                return self._resume_request if self._resume_request is not None and result == 0 else result
                        except ValueError as exc:
                            self.console.note(f"[提示] {exc}")
                        except Exception as exc:
                            self.console.note(f"[会话操作失败] {type(exc).__name__}: {exc}")
                            return 2
                    else:
                        try:
                            expanded = self._skills.expand_mentions(text) if self._skills else text
                            content = attachments.compose(text, expanded)
                            if self._active is not None:
                                self.session.steer(content)
                                self.console.note("[已排队] 引导消息等待接纳。")
                            else:
                                self._active = asyncio.create_task(run_turn(self.session, self.console, content, display_text=text))
                                prompt.app.invalidate()
                        except (ValueError, OSError, UnicodeError) as exc:
                            self.console.note(f"[输入] {exc}")
                    await self.console.flush_output()
            finally:
                if reader is not None:
                    reader.cancel()
                    await asyncio.gather(reader, return_exceptions=True)
                try:
                    await self._stop_active()
                    await self.console.flush_output()
                finally:
                    self.console.set_output_flush(None)
                    self.console.rich.file = original_output
                    self.console.rich.width_provider = None
                    output.restore_transcript()
                    output.close()
                    preview.close()
