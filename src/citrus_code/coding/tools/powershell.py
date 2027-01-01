from .powershell_runtime import PowerShellRuntime
from .shell import ShellTool


class PowerShellTool(ShellTool):
    name: str = "powershell"

    def configure(self, runtime: PowerShellRuntime) -> None:
        self._shell_path = runtime.path
        chains = "supported" if runtime.supports_chains else "unsupported"
        self.description += f" PowerShell {runtime.version}. Pipeline chains (&& and ||) are {chains}."
