import ctypes
import os
import subprocess
import sys
import tempfile
import time
import unittest
from ctypes import wintypes
from pathlib import Path

from citrus_code.cli.process_guard import supervise_cli_processes


def launch_fixture(role: str, folder: Path) -> None:
    if role == "owner":
        supervise_cli_processes()
        supervise_cli_processes()
    if role != "grandchild":
        child = "child" if role == "owner" else "grandchild"
        subprocess.Popen([sys.executable, __file__, child, str(folder)], creationflags=subprocess.CREATE_NO_WINDOW)
    (folder / role).write_text(str(os.getpid()), encoding="ascii")
    time.sleep(30)


@unittest.skipUnless(os.name == "nt", "Windows Job Objects")
class ProcessGuardTest(unittest.TestCase):
    def test_forced_owner_exit_collects_children_and_grandchildren(self):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        with tempfile.TemporaryDirectory() as folder:
            owner = subprocess.Popen([sys.executable, __file__, "owner", folder],
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            handles = []
            try:
                for role in ("child", "grandchild"):
                    file = Path(folder) / role
                    deadline = time.monotonic() + 15
                    while not file.exists() or not file.stat().st_size:
                        self.assertIsNone(owner.poll())
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(0.05)
                    handle = kernel.OpenProcess(0x00100000, False, int(file.read_text(encoding="ascii")))
                    self.assertTrue(handle)
                    handles.append(handle)
                    self.assertEqual(kernel.WaitForSingleObject(handle, 0), 258)  # WAIT_TIMEOUT
                owner.kill()
                owner.wait(timeout=5)
                for handle in handles:
                    self.assertEqual(kernel.WaitForSingleObject(handle, 5000), 0)
            finally:
                if owner.poll() is None:
                    owner.kill()
                owner.wait(timeout=5)
                for handle in handles:
                    kernel.CloseHandle(handle)


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] in {"owner", "child", "grandchild"}:
    launch_fixture(sys.argv[1], Path(sys.argv[2]))
elif __name__ == "__main__":
    unittest.main()
