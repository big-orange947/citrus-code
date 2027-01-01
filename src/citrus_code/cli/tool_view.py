"""Compact, width-aware rows shared by live output and session replay."""

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from rich.padding import Padding
from rich.text import Text

from .theme import clean_text


GROUP_LABELS = {"read": "读取", "grep": "搜索", "find": "查找", "ls": "列目录",
                "edit": "编辑", "write": "写入", "apply_patch": "补丁",
                "bash": "命令", "powershell": "命令", "lsp": "LSP", "tool_search": "查工具"}

LineChanges = tuple[tuple[str, int, int], ...]
INLINE_TOOL_LIMIT = 4


def change_label(added: int, removed: int) -> Text:
    return Text.assemble((f"  +{added}", "success"), (f" -{removed}", "error"))


@dataclass
class ToolEntry:
    name: str
    summary: str
    output: str
    failed: bool
    elapsed: Optional[float]
    command: str = ""
    changes: LineChanges = ()
    expanded: bool = False
    status: Optional[Text] = None
    running: bool = False

    def __rich_console__(self, console, options):
        width = options.max_width
        row = Text("   ▾ " if self.expanded else "   ▸ ", style="muted", no_wrap=True, overflow="ellipsis")
        row.append_text(self.status or tool_line(self.name, self.summary, "" if self.expanded else self.output,
                                                self.failed, self.elapsed, width - row.cell_len, self.changes,
                                                running=self.running))
        yield row
        if not self.expanded:
            if self.failed and self.output.strip():
                yield Text("        └ " + self.output.strip().partition("\n")[0],
                           style="error", no_wrap=True, overflow="ellipsis")
            return
        if self.command and (self.command != self.summary or len(self.command) + 24 > width):
            yield Padding(Text(self.command, style="info"), (0, 1, 0, 9))
        if self.name == "apply_patch":
            for path, added, removed in self.changes:
                yield Text.assemble("         " + path, change_label(added, removed))
        if self.output.strip():
            yield Padding(Text(self.output.rstrip(), style="error" if self.failed else "tool.detail"),
                          (0, 1, 0, 9))


@dataclass
class ToolGroup:
    """Consecutive calls within one work step, summarized once the list grows."""

    counts: Counter[str] = field(default_factory=Counter)
    failures: int = 0
    size: int = 0
    expanded: bool = False

    @property
    def grouped(self) -> bool:
        return self.size > INLINE_TOOL_LIMIT

    def __rich_console__(self, console, options):
        line = Text("   ▾ " if self.expanded else "   ▸ ", style="muted", no_wrap=True, overflow="ellipsis")
        if self.failures:
            line.append(f"{self.failures} 次失败   ", style="error")
        for index, (name, count) in enumerate(self.counts.items()):
            if index:
                line.append("   ")
            line.append(name + " ")
            line.append(str(count), style="bold")
            line.append(" 次")
        yield line


@dataclass
class WorkSection:
    """A foldable heading for the activity between user and assistant messages."""

    counts: Counter[str] = field(default_factory=Counter)
    failures: int = 0
    steps: int = 0
    expanded: bool = True
    thinking: Optional[float] = None
    elapsed: Optional[float] = None

    def __rich_console__(self, console, options):
        line = Text(" ▾ " if self.expanded else " ▸ ", style="work.title", no_wrap=True, overflow="ellipsis")
        line.append("工作过程")
        if self.thinking is not None:
            line.append(f"   思考 {self.thinking:.1f}s", style="work.time")
        if self.elapsed is not None:
            line.append(f"   总计 {self.elapsed:.1f}s", style="muted")
        if self.failures:
            line.append(f"   {self.failures} 次失败", style="error")
        if self.steps:
            line.append(f"   {self.steps} 步", style="muted")
        total = sum(self.counts.values())
        if self.expanded and total > INLINE_TOOL_LIMIT:
            line.append(f"   {total} 次调用", style="muted")
        else:
            for name, count in self.counts.items():
                line.append(f"   {name} {count} 次", style="muted")
        yield line


def shell_status(text: str, purpose: str = "") -> Optional[Text]:
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if (not isinstance(data, dict) or not isinstance(data.get("task_id"), str)
            or not data["task_id"].startswith("shell_")):
        return None
    state = str(data.get("status"))
    label = {"running": "已调度" if "elapsed_seconds" not in data else "运行中",
             "completed": "完成", "failed": "失败", "timed_out": "超时",
             "cancelled": "已取消", "expired": "离线超时", "unknown": "状态未知"}.get(state)
    if not label:
        return None
    style = {"completed": "success", "failed": "error", "timed_out": "error",
             "cancelled": "muted", "expired": "error", "unknown": "error"}.get(state, "accent")
    marker = {"completed": "●", "failed": "×", "timed_out": "×", "cancelled": "–",
              "expired": "×", "unknown": "?"}.get(state, "›")
    line = Text(f"  {marker}  ", style=style, no_wrap=True, overflow="ellipsis")
    task = " ".join(clean_text(data["task_id"]).split())
    line.append(f"后台 #{task[6:14]}  ", style="info")
    line.append(label)
    if isinstance(data.get("elapsed_seconds"), (int, float)):
        line.append(f"  {data['elapsed_seconds']:.1f}s", style="muted")
    if state == "running" and isinstance(data.get("output_idle_seconds"), (int, float)):
        idle = data["output_idle_seconds"]
        line.append(f"  {idle:.0f}s 无新输出" if idle >= 1 else "  刚刚更新", style="muted")
    if isinstance(data.get("exit_code"), int):
        line.append(f"  退出码 {data['exit_code']}", style="muted")
    if purpose:
        line.append("  " + purpose, style="default")
    return line


def tool_line(name: str, summary: str, text: str, failed: bool,
              elapsed: Optional[float], width: int, changes: LineChanges = (), *, running: bool = False) -> Text:
    """Reserve time on the right, truncate by terminal columns, and keep paths readable."""
    state_style = "accent" if running else "error" if failed else "success"
    line = Text(" ◦  " if running else " ×  " if failed else " ●  ", style=state_style,
                no_wrap=True, overflow="ellipsis")
    label = " ".join(clean_text(name).split())
    style = "accent" if name in ("write", "edit", "apply_patch") else "info"
    line.append(label, style=style)
    suffix = ""
    if elapsed is not None and (failed or elapsed >= 0.1):
        suffix = f"  {elapsed:.1f}s" if elapsed >= 0.1 else f"  {elapsed * 1000:.0f}ms"
    if failed:
        suffix = "  失败" + suffix
    if running:
        suffix = f"  执行中  {elapsed or 0:.1f}s"
        line.truncate(max(1, width - Text(suffix).cell_len), overflow="ellipsis")
    summary = " ".join(clean_text(summary).split())
    detail = Text(summary, style="default")
    if not failed:
        output = text.strip()
        if name in ("read", "bash", "powershell", "ls", "find", "grep") and output:
            if "\n" not in output and len(output) <= 48 and output != "(no output)":
                detail.append("  ·  " + " ".join(output.split()), style="muted")
            elif "\n" in output:
                count = output.count("\n") + 1
                detail.append(f"  ·  {count} 行", style="muted")
    stats = Text()
    if changes and not failed:
        stats = change_label(sum(item[1] for item in changes), sum(item[2] for item in changes))
        if width - line.cell_len - stats.cell_len - len(suffix) < 16:
            suffix = ""
    available = max(0, width - line.cell_len - stats.cell_len - Text(suffix).cell_len - 2)
    if Text(summary).cell_len > available and name in ("read", "write", "edit") and summary:
        filename = summary.replace("\\", "/").rsplit("/", 1)[-1]
        if filename and filename != summary:
            detail = Text("…/" + filename, style="default")
    detail.truncate(available, overflow="ellipsis")
    if detail.plain:
        line.append("  ")
        line.append_text(detail)
    line.append_text(stats)
    line.append(suffix, style=state_style if failed or running else "muted")
    line.truncate(max(1, width), overflow="ellipsis")
    return line
