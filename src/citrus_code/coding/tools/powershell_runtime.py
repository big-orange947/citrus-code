"""Resolve and probe the executable once, before publishing its capabilities."""
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional


@dataclass(frozen=True)
class PowerShellRuntime:
    path: str
    version: str

    @property
    def supports_chains(self) -> bool:
        return int(self.version.split(".")[0]) >= 7


def _candidates() -> Iterator[Path]:
    for key, suffix in (
        ("ProgramFiles", "PowerShell/7/pwsh.exe"),
        ("LOCALAPPDATA", "Programs/PowerShell/7/pwsh.exe"),
    ):
        base = os.environ.get(key)
        if base:
            yield Path(base) / suffix
    if os.name == "nt":
        # Older shutil.which implementations implicitly search the current
        # directory on Windows. Never probe a project binary at startup.
        for directory in os.get_exec_path():
            folder = Path(directory.strip('"'))
            if folder.is_absolute() and folder != Path.cwd():
                yield folder / "pwsh.exe"
        yield Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    else:
        path = shutil.which("pwsh")
        if path:
            yield Path(path)


@lru_cache(maxsize=8)
def _probe(path: str) -> PowerShellRuntime:
    result = subprocess.run(
        [path, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
         "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); "
         "$PSVersionTable.PSVersion.ToString(); [Diagnostics.Process]::GetCurrentProcess().MainModule.FileName"],
        stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=5,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    version, executable = result.stdout.decode("utf-8-sig").splitlines()
    if not re.fullmatch(r"\d+(?:\.\d+){1,3}", version):
        raise ValueError("无法识别 PowerShell 版本")
    # MSIX PowerShell breaks away from the supervisor's job even if launched
    # by real path. Match the package directory, not every WindowsApps path.
    if Path(executable).parent.name.casefold().startswith(("microsoft.powershell_", "microsoft.powershellpreview_")):
        raise ValueError("MSIX 版 PowerShell 无法保证进程回收，请使用 MSI 或 ZIP 版")
    if not Path(executable).is_absolute() or not Path(executable).is_file():
        raise ValueError("无法定位 PowerShell 可执行文件")
    return PowerShellRuntime(executable, version)


def resolve_powershell(configured: Optional[str] = None) -> PowerShellRuntime:
    if configured is not None:
        if not Path(configured).is_absolute():
            raise ValueError("powershell_path 必须是可执行文件的绝对路径")
        candidates = [Path(configured)]
    else:
        candidates = list(dict.fromkeys(_candidates()))
    for path in candidates:
        if path.is_absolute() and path.is_file():
            try:
                return _probe(str(path))
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                if configured is not None:
                    raise ValueError(f"无法使用 powershell_path 指定的程序：{configured} ({exc})") from None
                continue
    if configured is not None:
        raise ValueError(f"无法启动或识别 powershell_path 指定的程序：{configured}")
    raise FileNotFoundError("未找到可用的 PowerShell，请安装 PowerShell 7 或配置 powershell_path。")
