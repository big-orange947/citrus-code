"""Compact task markers and citrus portraits for the task inspector."""
from dataclasses import dataclass
from typing import Optional

from prompt_toolkit.formatted_text import FormattedText
from rich.text import Text

from ..coding.subagent_manager import ChildTask
from .theme import ERROR, MUTED, SUCCESS, clean_text


MARKER = "#b4b4df"
BLINK_INTERVAL = 0.6


@dataclass(frozen=True)
class Fruit:
    name: str
    icon: str
    leaf: str
    body: tuple[str, ...]

    def badge(self, number: int) -> str:
        return f"{self.icon}  #{number:02d}"

    def portrait(self) -> Text:
        return Text.assemble((self.leaf + "\n", MUTED), ("\n".join(self.body), MARKER),
                             (f"  {self.name}", MUTED))


FRUITS = (
    Fruit("Lemon", "◇", "      ▄▀▀", ("  ▄█████▀", "▗██ ▀█ ██", "▀██████▀ ")),
    Fruit("Lime", "○", "  ▀▄ ▄▀", (" ▄████▄", "██ ██ ██", " ▀████▀")),
    Fruit("Mikan", "△", "     ▄▀▀", (" ▄██████▄", "██ ▀██ ▀██", " ▀██████▀")),
    Fruit("Grapefruit", "□", "    ▄▀▀▀", (" ▄██████▄", "██ ████ ██", "▀██▄▀▀▄██▀", "  ▀████▀")),
    Fruit("Kumquat", "▽", "   ▄▀", (" ▄██▄", "█ ██ █", " ▀██▀")),
)

STATES = {"running": "运行中", "completed": "完成  ", "failed": "失败  ", "cancelled": "已取消"}


def _row(record: ChildTask, now: Optional[float]) -> list[tuple[str, str]]:
    # Only live views supply a frame time. Keep the cursor cell even when hidden.
    cursor = " "
    if record.status == "running" and now is not None:
        elapsed = max(0.0, now - record.started)
        if int(now / BLINK_INTERVAL) % 2 == 0:
            cursor = "_"
    else:
        elapsed = record.elapsed
    badge = FRUITS[record.slot].badge(record.number)
    color = {"completed": SUCCESS, "failed": ERROR}.get(record.status, MUTED)
    title = " ".join(clean_text(record.description).split())[:32]
    if record.worktree:
        label = "隔离"
        if record.worktree.applied:
            label = "已应用"
        elif record.worktree.digest:
            label = "有补丁"
        title = f"[{label}] {title}"
    return [
        (badge + cursor, MARKER),
        ("  " + STATES[record.status], color),
        (f"  {elapsed:6.1f}s  ", MUTED),
        (title, ""),
    ]


def child_line(record: ChildTask, *, now: Optional[float] = None) -> Text:
    return Text.assemble(*_row(record, now), no_wrap=True, overflow="ellipsis")


def child_fragments(record: ChildTask, *, now: Optional[float] = None) -> FormattedText:
    return FormattedText([(f"fg:{color}" if color else "", text) for text, color in _row(record, now)])
