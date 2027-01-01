"""Explicit Windows clipboard paste. Only the visible draft markers attach images."""

import base64
import os
import re
import subprocess
from pathlib import Path
from typing import Union

from ..ai.types import ImageContent, TextContent, ToolContent, UserInput


MAX_IMAGES = 4
MAX_BYTES = 8 * 1024 * 1024
_MARKER = re.compile(r"\[图片 [0-9]+\]")

# Windows PowerShell includes Windows Forms. Read one clipboard snapshot on an
# STA thread. No clipboard data ever becomes executable command text or a file.
_READ = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
$clip = [Windows.Forms.Clipboard]::GetDataObject()
if ($null -eq $clip) { exit 0 }
if ($clip.GetDataPresent('Bitmap')) {
    $image = $clip.GetData('Bitmap')
    $stream = New-Object IO.MemoryStream
    try {
        if ($image.Width * [long]$image.Height -gt 32000000) { exit 2 }
        $image.Save($stream, [Drawing.Imaging.ImageFormat]::Png)
        if ($stream.Length -gt 8388608) { exit 2 }
        [Console]::Write('png:' + [Convert]::ToBase64String($stream.ToArray()))
    } finally {
        $stream.Dispose()
        $image.Dispose()
    }
} elseif ($allowText -and $clip.GetDataPresent('UnicodeText')) {
    $text = $clip.GetData('UnicodeText')
    [Console]::Write('text:' + [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($text)))
}
"""


def read_clipboard(allow_text: bool) -> Union[str, ImageContent]:
    exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = ("$allowText=$true\n" if allow_text else "$allowText=$false\n") + _READ
    try:
        result = subprocess.run(
            [str(exe), "-NoProfile", "-NonInteractive", "-STA", "-Command", script],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW, timeout=6, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("读取剪贴板失败，请重试或直接提供图片文件路径。") from exc
    if result.returncode == 2:
        raise ValueError("图片过大，请裁剪至 3200 万像素、8 MiB 以内。")
    if result.returncode:
        raise ValueError("无法读取剪贴板，请重新复制后再试。")
    kind, _, data = result.stdout.strip().partition(b":")
    if kind == b"png" and data.startswith(b"iVBORw0KGgo") and len(data) <= 4 * ((MAX_BYTES + 2) // 3):
        return ImageContent(data=data.decode("ascii"), mime_type="image/png")
    if kind == b"text" and allow_text:
        return base64.b64decode(data, validate=True).decode("utf-8").replace("\r\n", "\n")
    raise ValueError("剪贴板中没有可粘贴的图片，请先截图或复制图片。")


class ImageDraft:
    def __init__(self) -> None:
        self.images: dict[str, ImageContent] = {}
        self.number = 0

    def add(self, image: ImageContent, text: str) -> str:
        self.images = {key: item for key, item in self.images.items() if key in text}
        if len(self.images) >= MAX_IMAGES:
            raise ValueError(f"每条消息最多粘贴 {MAX_IMAGES} 张图片。")
        self.number += 1
        while f"[图片 {self.number}]" in text:
            self.number += 1
        marker = f"[图片 {self.number}]"
        self.images[marker] = image
        return marker

    def compose(self, text: str, expanded: str) -> UserInput:
        # Resolve only markers in the typed text, never ones in appended skill instructions.
        parts: list[ToolContent] = []
        start = 0
        for match in _MARKER.finditer(text):
            image = self.images.pop(match.group(), None)
            if image is None:
                continue
            if match.start() > start:
                parts.append(TextContent(text=text[start:match.start()]))
            parts.append(image)
            start = match.end()
        if not parts:
            return expanded
        if not expanded.startswith(text):
            raise ValueError("输入内容已改变，请重新粘贴图片。")
        if expanded[start:]:
            parts.append(TextContent(text=expanded[start:]))
        return parts
