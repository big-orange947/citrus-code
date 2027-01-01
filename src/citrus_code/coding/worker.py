"""Local background shell supervision. Only the worker launches or stops its command."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .session.checkpoints import save_checkpoint
from .session.lease import session_lease
from .session.shell_effect import ShellJournal
from .tools.local_shell import LocalShellOperations

DETACHED_SECONDS = 24 * 60 * 60
HEARTBEAT_SECONDS = 10
POLL_SECONDS = 0.25


class WorkerState(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    key: str = Field(pattern=r"^[0-9a-f]{64}$")
    instance: str = Field(pattern=r"^[0-9a-f]{32}$")
    tool: Literal["bash", "powershell"]
    started: float = Field(gt=0, allow_inf_nan=False)
    pid: int = Field(gt=0)
    status: Literal["running", "completed", "failed", "cancelled", "timed_out", "expired", "unknown"]
    exit_code: Optional[int] = None
    finished: Optional[float] = None
    error: Optional[str] = None


def worker_dir(journal: ShellJournal) -> Path:
    # Session files can come from a checkout. Never use a control path from JSONL.
    identity = os.path.normcase(str(journal.path.absolute()))
    return Path.home() / ".citrus-code" / "workers" / sha256(identity.encode()).hexdigest()


class Worker:
    """The command is sent once over a private pipe, never loaded from a checkpoint."""

    def __init__(self, journal: ShellJournal, tool: str):
        self.directory = worker_dir(journal)
        self.path = self.directory / "state.json"
        self.key = journal.key
        self.tool = tool
        self.instance = uuid4().hex
        self.state: Optional[WorkerState] = None
        self.detached = False

    @property
    def output(self) -> Path:
        return self.directory / "output.log"

    @property
    def lease(self) -> Path:
        return self.directory / self.instance

    def read(self) -> WorkerState:
        if self.path.resolve() != self.path or self.path.stat().st_size > 8192:
            raise ValueError("后台命令记录路径或长度无效")
        state = WorkerState.model_validate_json(self.path.read_bytes())
        if state.key != self.key or state.tool != self.tool:
            raise ValueError("后台命令与原调用不匹配")
        if self.state and (state.instance, state.pid, state.started) != (
                self.instance, self.state.pid, self.state.started):
            raise ValueError("后台命令执行器身份已变化")
        return state

    @classmethod
    def find(cls, journal: ShellJournal, tool: str) -> Optional[Worker]:
        worker = cls(journal, tool)
        try:
            state = worker.read()
        except (OSError, ValueError, RuntimeError):
            return None
        worker.instance = state.instance
        worker.state = state
        return worker

    def poll(self) -> WorkerState:
        state = self.read()
        if state.instance != self.instance:
            raise ValueError("后台命令实例不匹配")
        if state.status == "running":
            # A lock tied to this launch is released by the OS on death. Never
            # send a signal to an integer PID recovered from disk.
            try:
                with session_lease(self.lease):
                    state = self.read()  # Final result may have raced the first read.
                    if state.status == "running":
                        state.status = "unknown"
                        state.error = "执行器意外退出，请核实产物和进程，勿直接重试。"
            except RuntimeError as exc:
                if not isinstance(exc.__cause__, OSError):
                    raise
        self.state = state
        return state

    def _spawn(self, cwd: Path, shell_path: Optional[str], command: str, timeout: Optional[float]) -> subprocess.Popen:
        self.directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.directory.mkdir(mode=0o700)
        if self.directory.resolve() != self.directory:
            raise ValueError("后台任务目录无效")
        payload = json.dumps(dict(directory=str(self.directory), cwd=str(cwd.absolute()), key=self.key, tool=self.tool,
                                  instance=self.instance, command=command, timeout=timeout,
                                  shell_path=shell_path, detached_seconds=DETACHED_SECONDS)).encode()
        flags = 0
        if os.name == "nt":
            flags = subprocess.CREATE_BREAKAWAY_FROM_JOB | subprocess.DETACHED_PROCESS
        process = subprocess.Popen(
            [sys.executable, "-I", "-m", "citrus_code.cli.worker"],
            # The interpreter and its Windows venv launcher can outlive the result.
            # Only the command should hold the workspace as its current directory.
            cwd=Path(sys.executable).parent, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            close_fds=True, creationflags=flags, start_new_session=os.name != "nt",
        )
        # Reap on normal exit, without making interpreter shutdown wait for the command.
        threading.Thread(target=process.wait, daemon=True).start()
        assert process.stdin is not None
        with process.stdin:
            process.stdin.write(payload)
        return process

    async def launch(self, cwd: Path, shell_path: Optional[str], command: str, timeout: Optional[float]) -> None:
        process = await asyncio.to_thread(self._spawn, cwd, shell_path, command, timeout)
        deadline = time.monotonic() + 30
        while not self.path.exists():
            if process.returncode is not None and not self.path.exists():
                raise RuntimeError(f"后台执行器未能启动，退出码 {process.returncode}")
            if time.monotonic() >= deadline:
                raise RuntimeError("未收到执行器启动确认，请核实实际状态后再试。")
            await asyncio.sleep(0.05)
        # The owner must have observed the receipt before the command can run.
        # Reattachment never writes this marker or resubmits a command.
        if self.poll().status == "running":
            self.lease.with_suffix(".start").touch()

    async def watch(self) -> WorkerState:
        renewal = 0.0
        while True:
            state = self.poll()
            if state.status != "running":
                return state
            if time.monotonic() >= renewal:
                self.lease.with_suffix(".heartbeat").touch()
                renewal = time.monotonic() + HEARTBEAT_SECONDS
            await asyncio.sleep(POLL_SECONDS)

    async def cancel(self) -> None:
        if self.detached:
            return
        self.lease.with_suffix(".cancel").touch()
        await asyncio.wait_for(self.watch(), timeout=15)

    def committed(self, keep_output: bool) -> None:
        if not self.state or self.state.status in ("running", "unknown"):
            return
        paths = [self.path, self.lease.with_suffix(".start"), self.lease.with_suffix(".heartbeat"), self.lease.with_suffix(".cancel"),
                 self.lease.with_suffix(".jsonl.lock")]
        if not keep_output:
            paths.append(self.output)
        for path in paths:
            with suppress(OSError):
                path.unlink(missing_ok=True)
        with suppress(OSError):
            self.directory.rmdir()


async def run_worker(*, directory: str, cwd: str, key: str, tool: Literal["powershell", "bash"], instance: str,
                     command: str, timeout: Optional[float], shell_path: Optional[str],
                     detached_seconds: float) -> None:
    folder = Path(directory)
    state = WorkerState(key=key, instance=instance, tool=tool, started=time.time(), pid=os.getpid(),
                        status="running")
    lease = folder / instance
    heartbeat = lease.with_suffix(".heartbeat")
    cancel = lease.with_suffix(".cancel")
    path = folder / "state.json"
    with session_lease(lease), (folder / "output.log").open("xb") as output:
        heartbeat.touch()
        save_checkpoint(path, state)
        try:
            deadline = time.monotonic() + 30
            while not lease.with_suffix(".start").exists():
                if time.monotonic() >= deadline or cancel.exists():
                    state.status = "cancelled"
                    state.error = "未收到启动确认，命令未执行。"
                    return
                await asyncio.sleep(0.05)
            if cancel.exists():
                state.status = "cancelled"
                return
            task = asyncio.create_task(LocalShellOperations().execute(
                command, Path(cwd), shell=tool, shell_path=shell_path, timeout=timeout, output=output,
            ))
            try:
                while not task.done():
                    await asyncio.wait([task], timeout=POLL_SECONDS)
                    if task.done():
                        break
                    expired = time.time() - heartbeat.stat().st_mtime >= detached_seconds
                    if cancel.exists() or expired:
                        state.status = "expired" if expired else "cancelled"
                        return
                result = task.result()
                state.exit_code = result.exit_code
                state.status = "timed_out" if result.timed_out else ("failed" if result.exit_code else "completed")
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        except Exception as exc:
            state.status = "failed"
            state.error = str(exc)[:500]
        finally:
            output.close()
            state.finished = time.time()
            save_checkpoint(path, state)
