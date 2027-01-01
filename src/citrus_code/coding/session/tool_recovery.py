"""Inspect local evidence for one interrupted call. Never invoke a tool here."""
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ...ai.types import ToolCall, UserMessage
from ..memory import LIMIT, RememberArgs
from ..tools.paths import resolve_to_cwd
from ..tools.apply_patch import PatchArguments
from .checkpoints import ChildRun, FileEffect, PatchEffect, evidence_path
from .child_results import ExploreBatchArguments, child_session_path, completed_child_result, split_child_result
from .manager import SessionManager
from .shell_effect import ShellEffect, ShellJournal, shell_task_id
from ..worker import Worker
from .storage import SessionConflictError
from .types import RuntimeEntry, SessionMessageEntry


@dataclass(frozen=True)
class Recovery:
    text: str
    is_error: bool = False


UNKNOWN = Recovery(
    "Execution status unknown. Inspect the actual state before deciding whether to retry. "
    "Do not repeat side effects without verification.", True,
)
NOT_STARTED = Recovery("The tool was not executed. Decide whether it is still needed.", True)
REQUERY = Recovery(
    "只读查询的结果缺失。如果仍需要这些信息，请重新调用工具，以当前数据为准。", True,
)


def _file(manager: SessionManager, call: ToolCall, intent: RuntimeEntry) -> Recovery:
    if manager.file_path:
        effect = FileEffect.load(manager.file_path, intent)
        root = Path(manager.header.cwd)
        target = call.arguments.get("path")
        if effect and isinstance(target, str) and resolve_to_cwd(target, root) == root / effect.path:
            detail, outcome = effect.inspect(root)
            return Recovery(detail, outcome != "expected")
    return UNKNOWN


def _patch(manager: SessionManager, call: ToolCall, intent: RuntimeEntry) -> Recovery:
    if not manager.file_path:
        return UNKNOWN
    # Persisted sessions can contain patches dispatched through tool_call.
    args = PatchArguments.model_validate(call.arguments if call.name == "apply_patch" else call.arguments.get("arguments"))
    record = PatchEffect.model_validate_json(evidence_path(manager.file_path, intent.id).read_bytes())
    root = Path(manager.header.cwd)
    if args.relative_paths(root) != tuple(effect.path for effect in record.files):
        return UNKNOWN
    states = [effect.inspect(root) for effect in record.files]
    return Recovery("\n".join(text for text, _ in states), any(state != "expected" for _, state in states))


def _shell(manager: SessionManager, call: ToolCall, intent: RuntimeEntry) -> Recovery:
    if not manager.file_path:
        return UNKNOWN
    if call.arguments.get("background") is True:
        journal = ShellJournal(manager.file_path, intent.id)
        if Worker.find(journal, call.name):
            return Recovery(json.dumps({"task_id": shell_task_id(journal.key), "tool": call.name,
                                        "owner": "worker", "status": "running"}))
    if call.arguments.get("action") in ("status", "wait", "cancel"):
        return Recovery("后台命令管理请求中断。请先查询原任务状态，不要重复执行命令。", True)
    effect = ShellEffect.load(manager.file_path, intent.id, call.name)
    log = effect.describe_log()
    if effect.exit_code is None:
        return Recovery(
            "命令状态未知 (unknown)。没有退出记录，请先检查相关进程、日志和目标产物，勿直接重跑。\n" + log, True,
        )
    if effect.timed_out:
        return Recovery(f"命令已超时，退出码 {effect.exit_code}。请检查部分执行的影响。\n{log}", True)
    return Recovery(
        f"命令已结束，退出码 {effect.exit_code}。请根据日志和实际产物核实任务结果。\n{log}",
        effect.exit_code != 0,
    )


def _memory(manager: SessionManager, call: ToolCall, intent: RuntimeEntry) -> Recovery:
    args = RememberArgs.model_validate(call.arguments)
    if args.scope != "project" or "\n" in args.content or "\r" in args.content:
        return UNKNOWN
    path = Path(manager.header.cwd) / ".citrus-code" / "memory" / "memory_summary.md"
    if path.resolve() != path or not path.is_file():
        return UNKNOWN
    user = next((entry for entry in reversed(manager.get_branch())
                 if isinstance(entry, SessionMessageEntry) and isinstance(entry.message, UserMessage)), None)
    if user:
        expected = f"- {args.content} <!-- source: {manager.header.id}/{user.id} -->"
        with path.open(encoding="utf-8") as stream:
            if expected in stream.read(LIMIT + 1).splitlines():
                return Recovery("项目记忆中已找到同一来源和内容的记录，无需重复保存。")
    return UNKNOWN


def _child(manager: SessionManager, call: ToolCall, intent: RuntimeEntry) -> Recovery:
    result = completed_child_result(manager, call.id)
    if result is not None:
        return Recovery(result)
    if call.name == "agent":
        path = child_session_path(manager, call.id)
        run = ChildRun.load(path)
        if run and run.status == "running":
            return Recovery(json.dumps({"status": "running", "agent_id": run.number, "source_id": path.stem}))
    return UNKNOWN


def _batch(manager: SessionManager, call: ToolCall, intent: RuntimeEntry) -> Recovery:
    batch = ExploreBatchArguments.model_validate(call.arguments)
    lines = []
    statuses = []
    incomplete = False
    for index, item in enumerate(batch.tasks, 1):
        try:
            result = completed_child_result(manager, call.id, index)
        except (OSError, ValueError, SessionConflictError):
            result = None
        if result is None:
            incomplete = True
            statuses.append(f"{index} 未完成")
            lines.append(f"### 子智能体 {index}：{item.task}\n状态：未知或未完成，请检查子会话；没有自动重试。")
        else:
            statuses.append(f"{index} 完成")
            summary, _ = split_child_result(result)
            lines.append(f"### 子智能体 {index}：{item.task}\n状态：完成\n{summary}")
    return Recovery("子任务状态：" + " · ".join(statuses) + "\n\n" + "\n\n".join(lines), incomplete)


_INSPECTORS: dict[str, Callable[[SessionManager, ToolCall, RuntimeEntry], Recovery]] = {
    "write": _file, "edit": _file, "apply_patch": _patch,
    "bash": _shell, "powershell": _shell,
    "remember": _memory,
    "agent": _child, "explore_agent": _child, "explore_agents": _batch,
}


def inspect_call(manager: SessionManager, call: ToolCall, intent: Optional[RuntimeEntry]) -> Recovery:
    if intent is None:
        return NOT_STARTED if manager.header.version >= 2 else UNKNOWN
    if call.name == "ask_user":
        return Recovery("提问中断，未收到完整答复记录。不要假定用户已选择或授权。", True)
    if call.name in ("read", "ls", "find", "grep", "session_search", "memory_search", "recall_tool_result", "tool_search"):
        return REQUERY
    if call.name == "lsp" or (call.name == "tool_call" and call.arguments.get("name") == "lsp"):
        return REQUERY
    if call.name == "tool_call" and call.arguments.get("name") in ("web_search", "web_fetch"):
        return Recovery("网页请求结果缺失，按需重新查询。搜索可能已消耗额度。", True)
    inspector = _INSPECTORS.get(call.name)
    if call.name == "tool_call" and call.arguments.get("name") == "apply_patch":
        inspector = _patch
    if inspector:
        try:
            return inspector(manager, call, intent)
        except (OSError, ValueError, RuntimeError):
            # Missing or inconsistent evidence cannot establish success.
            return UNKNOWN
    return UNKNOWN
