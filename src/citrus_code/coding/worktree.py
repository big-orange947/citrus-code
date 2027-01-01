"""Detached Git checkouts for isolated children and explicit patch delivery."""
from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path
from typing import Callable, Optional

from .tools.processes import find_executable
from .workspace import SharedWorkspace


class Worktree:
    def __init__(self, root: Path, session: Path) -> None:
        self.root = root.resolve()
        self.patch = session.with_suffix(".patch")
        self.base = ""
        self.directory: Optional[Path] = None
        self.files: tuple[str, ...] = ()
        self.digest = b""
        self.applied = False
        self._git_path = ""

    def _git(self, cwd: Path, *args: str, data: Optional[bytes] = None) -> bytes:
        env = {k: v for k, v in os.environ.items() if k not in {
            "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_PREFIX",
        }}
        env["GIT_TERMINAL_PROMPT"] = "0"
        try:
            process = subprocess.run(
                [self._git_path, "--no-pager", "--literal-pathspecs", "-c", "core.fsmonitor=false",
                 "-c", f"core.hooksPath={os.devnull}", *args],
                cwd=cwd, env=env, input=data if data is not None else b"", capture_output=True, timeout=120,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"Git {args[0]} 超时") from exc
        if process.returncode:
            error = process.stderr.decode("utf-8", errors="replace").strip()[:600]
            raise ValueError(error or f"Git {args[0]} 失败")
        return process.stdout

    async def run(self, operation: Callable[[], None]) -> None:
        # Do not release a slot or remove a checkout while Git is still using it.
        task = asyncio.create_task(asyncio.to_thread(operation))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise

    def _open_repo(self) -> None:
        git = Path(find_executable("git")).resolve()
        if git.is_relative_to(self.root):
            raise PermissionError("不能使用项目目录内的 Git 可执行文件")
        self._git_path = str(git)
        if self._git(self.root, "rev-parse", "--show-prefix").strip():
            raise ValueError("worktree 模式请从 Git 仓库根目录启动")

    def resume(self, directory: Path, base: str) -> None:
        self._open_repo()
        if (directory.parent != Path(tempfile.gettempdir()).resolve()
                or not directory.name.startswith("citrus-agent-")
                or not directory.is_dir() or directory.resolve() != directory):
            raise ValueError("原隔离工作树不存在或路径已变化，拒绝接管")
        entries = self._git(self.root, "worktree", "list", "--porcelain", "-z").split(b"\0\0")
        for entry in entries[1:]:
            lines = entry.split(b"\0")
            if (lines[0].startswith(b"worktree ") and Path(os.fsdecode(lines[0][9:])) == directory
                    and b"detached" in lines and b"HEAD " + base.encode() in lines
                    and not any(line.startswith((b"locked", b"prunable")) for line in lines)):
                break
        else:
            raise ValueError("隔离工作树不属于原仓库或基线已改变")
        self.base = base
        self.directory = directory

    def create(self) -> None:
        self._open_repo()
        self.base = self._git(self.root, "rev-parse", "--verify", "HEAD^{commit}").decode("ascii").strip()
        directory = Path(tempfile.mkdtemp(prefix="citrus-agent-")).resolve()
        try:
            self._git(self.root, "worktree", "add", "--detach", str(directory), self.base)
        except BaseException:
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
            raise
        self.directory = directory

    def finish(self, changed: list[str]) -> None:
        directory = self.directory
        if directory is None:
            return
        self.files = tuple(changed)
        data = b""
        if self.files:
            # Intent-to-add exposes new files to diff in this detached index only.
            self._git(directory, "add", "-N", "-f", "--", *self.files)
            data = self._git(directory, "diff", "--binary", "--no-ext-diff", "--no-textconv",
                             "--no-color", "--no-renames", "--src-prefix=a/", "--dst-prefix=b/",
                             self.base, "--", *self.files)
        # Even an empty patch marks a finished export for session recovery.
        self.patch.parent.mkdir(parents=True, exist_ok=True)
        stream = tempfile.NamedTemporaryFile(dir=self.patch.parent, delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(self.patch)
        finally:
            temporary.unlink(missing_ok=True)
        if data:
            self.digest = sha256(data).digest()
        # Leave unexpected work intact, even if another process wrote into the checkout.
        if self._git(directory, "rev-parse", "HEAD").decode("ascii").strip() != self.base:
            raise ValueError("临时工作树的 HEAD 已改变，保留目录供检查")
        status = self._git(directory, "status", "--porcelain=v1", "-z", "--no-renames",
                           "--ignored", "--untracked-files=all")
        owned = {Path(name) for name in self.files}
        for entry in status.split(b"\0"):
            if entry and (entry[:2] not in (b" M", b" A") or Path(os.fsdecode(entry[3:])) not in owned):
                raise ValueError("临时工作树中存在额外改动，保留目录供检查")
        self._git(self.root, "worktree", "remove", *(["--force"] if status else []), str(directory))
        self.directory = None

    def read_patch(self) -> bytes:
        if not self.digest:
            raise ValueError("没有可用的隔离补丁。")
        data = self.patch.read_bytes()
        if sha256(data).digest() != self.digest:
            raise ValueError("补丁内容已变化，请手动检查。")
        return data

    def apply(self, workspace: SharedWorkspace) -> None:
        if self.applied:
            raise ValueError("该补丁已应用。")
        if self.root != workspace.root or not workspace.can_write or not workspace.idle.is_set():
            raise ValueError("需要空闲且可写的原项目目录。")
        data = self.read_patch()
        workspace.validate_paths(self.files)
        try:
            self._git(self.root, "diff", "--quiet", "--no-ext-diff", "--no-textconv",
                      self.base, "--", *self.files)
            self._git(self.root, "apply", "--check", "--whitespace=nowarn", "-", data=data)
        except ValueError as exc:
            raise ValueError(f"目标文件与隔离基线冲突，未应用补丁。{exc}") from exc
        with workspace.record_changes({self.root / name: None for name in self.files}):
            self._git(self.root, "apply", "--whitespace=nowarn", "-", data=data)
        workspace.mark_changed(self.files)
        self.applied = True
