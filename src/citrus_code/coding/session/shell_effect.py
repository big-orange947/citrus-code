"""Short-lived local receipts for commands without a committed tool result."""
from __future__ import annotations

import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .checkpoints import evidence_path, save_checkpoint


def shell_task_id(key: str) -> str:
    return "shell_" + key[:24]


class ShellEffect(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    key: str = Field(pattern=r"^[a-f0-9]{64}$")
    tool: Literal["bash", "powershell"]
    log: str = Field(pattern=r"^[a-z0-9_-]+\.log$")
    exit_code: Optional[int] = None
    timed_out: bool = False

    @classmethod
    def load(cls, session: Path, intent_id: str, tool: str) -> ShellEffect:
        path = evidence_path(session, intent_id)
        receipt = path.with_suffix(".shell.json")
        if receipt.resolve() != receipt or not receipt.is_file() or receipt.stat().st_size > 4096:
            raise ValueError("Invalid shell receipt")
        effect = cls.model_validate_json(receipt.read_bytes())
        if (effect.key != path.stem or effect.tool != tool
                or not effect.log.startswith(f"citrus-code-{tool}-{effect.key}-")
                or (effect.timed_out and effect.exit_code is None)):
            raise ValueError("Shell receipt does not match intent")
        return effect

    def describe_log(self) -> str:
        # Never inject raw output into restored history or follow a supplied path.
        path = Path(tempfile.gettempdir()).resolve() / self.log
        try:
            if path.resolve() == path and path.is_file():
                return f"本地输出日志（{path.stat().st_size} 字节，可能不完整）：{path}"
        except (OSError, RuntimeError):
            pass
        return "临时输出日志不可用。"


class ShellJournal:
    """Only the live writer owns cleanup, never delete paths read from disk."""

    def __init__(self, session: Path, intent_id: str) -> None:
        path = evidence_path(session, intent_id)
        self.path = path.with_suffix(".shell.json")
        self.key = path.stem
        self.output: Optional[Path] = None
        self.retain_output = False
        self.background = False
        self._effect: Optional[ShellEffect] = None

    def prepare(self, tool: str, output: Path) -> None:
        self.output = output
        self._effect = ShellEffect(key=self.key, tool=tool, log=output.name)
        save_checkpoint(self.path, self._effect)

    def finish(self, exit_code: int, timed_out: bool) -> None:
        if self._effect is None:
            raise RuntimeError("Shell log was not prepared")
        self._effect.exit_code = exit_code
        self._effect.timed_out = timed_out
        # The command has already run. A failed receipt update must not turn a
        # success into a retryable failure. Still deliver the normal tool result.
        with suppress(OSError):
            save_checkpoint(self.path, self._effect)

    def committed(self) -> None:
        if self.output is not None and not self.retain_output:
            with suppress(OSError):
                self.output.unlink(missing_ok=True)
        with suppress(OSError):
            self.path.unlink(missing_ok=True)
