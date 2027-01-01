"""A four-line project header alongside the Citrus mascot."""

from pathlib import Path

from rich.console import Group
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from .theme import LOGO, clean_text


def build_welcome(cwd: Path, *, resumed: bool, width: int, resume_hint: str = "") -> Padding:
    logo = Text(LOGO, style="accent", no_wrap=True)
    logo.stylize("welcome.leaf", 0, LOGO.index("\n"))
    grid = Table.grid(expand=True, padding=(0, 3))
    grid.add_column(width=11)
    grid.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
    path = " ".join(clean_text(str(cwd)).split())
    if Text(path).cell_len > width - 18 and cwd.name:
        path = "…/" + clean_text(cwd.name)
    hint = resume_hint or ("会话已恢复" if resumed else "/sessions  恢复上次会话")
    if resume_hint and Text(hint).cell_len > width - 18:
        hint = "/continue  继续任务"
    grid.add_row(logo, Group(
        Text.assemble(("Citrus Code", "accent"), ("  v1.3.0", "muted")),
        Text(path, style="muted"),
        Text(),
        Text(hint, style="accent" if resume_hint else "muted"),
    ))
    return Padding(grid, (1, 2, 0, 2))
