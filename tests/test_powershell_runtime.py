import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from citrus_code.cli.main import choose_tools, parse_options
from citrus_code.cli.prompts import build_system_prompt
from citrus_code.coding.tools import powershell_runtime as runtime
from citrus_code.coding.workspace import SharedWorkspace
from citrus_code.settings import SettingsStore


class PowerShellTests(unittest.IsolatedAsyncioTestCase):
    def test_default_and_read_only_tools(self):
        coding = choose_tools(parse_options(["task"]))
        readonly = choose_tools(parse_options(["--tools", "read-only", "task"]))
        self.assertEqual(set(readonly.tools), {"ls", "grep", "find", "read"})
        self.assertEqual(set(coding.tools), {*readonly.tools, "write", "edit", coding.shell})

    def test_project_cannot_select_executable(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / ".citrus-code/settings.json"
            path.parent.mkdir()
            path.write_text(json.dumps({"powershell_path": str(root / "test.exe")}), encoding="utf-8")
            with patch.object(Path, "home", return_value=root / "user"):
                with self.assertRaises(ValueError):
                    SettingsStore(root).load()
            self.assertEqual(SettingsStore(root, path).load().powershell_path, str(root / "test.exe"))
            with self.assertRaisesRegex(ValueError, "绝对路径"):
                runtime.resolve_powershell("pwsh.exe")

    def test_fallback_and_prompt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first, second = root / "pwsh.exe", root / "powershell.exe"
            first.touch()
            second.touch()
            legacy = runtime.PowerShellRuntime(str(second), "5.1.19041.1")
            with patch.object(runtime, "_candidates", return_value=[first, second]), \
                    patch.object(runtime, "_probe", side_effect=[OSError(), legacy]):
                self.assertEqual(runtime.resolve_powershell(), legacy)
            for host in (legacy, runtime.PowerShellRuntime(str(first), "7.5.0")):
                workspace = SharedWorkspace(root, ["powershell"], powershell=host)
                tool = workspace.tools()[0]
                self.assertEqual(tool.tool._shell_path, host.path)
                self.assertIn(host.version, tool.get_definition().description)
                prompt = build_system_prompt(root, ["powershell"], [], model_id="test", powershell=host)
                self.assertIn(host.version, prompt)
                self.assertEqual("不使用 &&" in prompt, host is legacy)

    def test_packaged_powershell_is_skipped_even_via_alias(self):
        with tempfile.TemporaryDirectory() as folder:
            alias = Path(folder) / "pwsh.exe"
            alias.touch()
            real = Path(folder) / "Microsoft.PowerShell_7.7.1.0_x64__8wekyb3d8bbwe" / "pwsh.exe"
            with patch.object(runtime.subprocess, "run") as run:
                run.return_value.stdout = f"7.7.1\n{real}\n".encode()
                with self.assertRaisesRegex(ValueError, "MSIX"):
                    runtime.resolve_powershell(str(alias))

    @unittest.skipUnless(os.name == "nt", "requires Windows PowerShell")
    async def test_real_command_and_unicode(self):
        host = runtime.resolve_powershell()
        with tempfile.TemporaryDirectory() as folder:
            workspace = SharedWorkspace(Path(folder), ["powershell"], powershell=host)
            command = "$PSVersionTable.PSVersion.ToString()"
            command += (" && " if host.supports_chains else "; ") + "Write-Output '柑橘'"
            result = await workspace.tools()[0].execute("test", {"command": command})
            self.assertEqual(result.details["shell"], host.path)
            self.assertEqual(result.content[0].text.splitlines(), [host.version, "柑橘"])
