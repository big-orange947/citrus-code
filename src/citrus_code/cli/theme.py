"""Shared terminal colors, original pixel citrus emblem, and safe display text."""

import re

from prompt_toolkit.styles import Style
from rich.theme import Theme


ACCENT = "#f1a574"
MUTED = "#9299a6"
BORDER = "#464b55"
SUCCESS = "#99bd91"
ERROR = "#f08080"
INFO = "#99bace"

LOGO = "\n".join((
    "      ▄█▀▀",
    " ▄█▀████▀█▄",
    " ██▄████▄██",
    "  ▀██████▀",
))

RICH_THEME = Theme({
    "accent": f"bold {ACCENT}", "muted": MUTED, "border": BORDER,
    "welcome.leaf": "#a8bf83", "request": "bold #f0f1f5 on #282b31",
    "request.label": "bold #a6d5ee on #282b31", "work": "#d0d4df",
    "work.title": "bold #c8b3fa", "work.time": "#bca6ee",
    "tool.detail": "#c9cbd1 on #333436",
    "success": SUCCESS, "error": ERROR, "info": INFO,
    "markdown.h1": f"bold {ACCENT}", "markdown.h2": f"bold {ACCENT}",
    "markdown.h3": f"bold {INFO}", "markdown.code": "#b1bced",
    "markdown.link": f"underline {INFO}", "markdown.link_url": MUTED,
    "markdown.block_quote": MUTED,
})

PROMPT_STYLE = Style.from_dict({
    "prompt": f"bold {ACCENT}", "placeholder": MUTED,
    "input.separator": BORDER, "bottom-toolbar": "noreverse",
    "bottom-toolbar.text": MUTED, "status": SUCCESS,
    "status.busy": ACCENT, "status.dim": MUTED, "status.model": "#c2c8d2",
    "status.error": ERROR, "status.work": "#c8b3fa",
    "effort.low": "#98c379", "effort.high": "#e5c07b", "effort.max": "#c6a0f6",
    "completion-menu.completion": "bg:#25272c #c9cdd3",
    "completion-menu.completion.current": f"bg:#45404a {ACCENT}",
    "completion-menu.meta.completion": f"bg:#25272c {MUTED}",
    "completion-menu.meta.completion.current": "bg:#45404a #e1e4e8",
    "completion-menu.scrollbar.background": f"bg:{BORDER}",
    "completion-menu.scrollbar.button": f"bg:{ACCENT}",
    "auto-suggestion": MUTED,
})

_CONTROL_SEQUENCES = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-_])"
    r"|[\x00-\x08\x0b-\x1f\x7f-\x9f]"
)


def clean_text(text: str) -> str:
    """Keep newlines and tabs, but strip embedded terminal commands."""
    return _CONTROL_SEQUENCES.sub("", text)


def format_context_window(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.0f}M"
    return f"{tokens / 1000:g}k"
