"""A single, serialized stdio language-server session."""
import asyncio
from contextlib import suppress
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
from typing import Optional
from urllib.parse import urlsplit
from urllib.request import url2pathname

from .processes import stop_process


class IndexPending(ValueError):
    """Keep the language server alive while the initial workspace scan finishes."""


def file_path(uri: str) -> Optional[Path]:
    parsed = urlsplit(uri)
    if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
        return None
    path = Path(url2pathname(parsed.path))
    if not path.is_absolute() or path.anchor.startswith("\\\\"):
        return None
    return path


@dataclass
class Buffer:
    text: str
    version: int
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    diagnostics: list = field(default_factory=list)


class LanguageServer:
    def __init__(self, root: Path, command: tuple[str, ...]):
        self.root = root
        self.command = command
        self.process: Optional[asyncio.subprocess.Process] = None
        self.reader: Optional[asyncio.Task] = None
        self.sequence = 0
        self.pending: dict[int, asyncio.Future] = {}
        self.documents: dict[Path, Buffer] = {}
        self.capabilities: dict = {}
        self.index_ready = asyncio.Event()
        self.folders = [{"uri": root.as_uri(), "name": root.name or str(root)}]

    async def _send(self, **message):
        assert self.process and self.process.stdin
        data = json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False).encode("utf-8")
        self.process.stdin.write(f"Content-Length: {len(data)}\r\n\r\n".encode("ascii") + data)
        await self.process.stdin.drain()

    async def _read(self):
        assert self.process and self.process.stdout
        stream = self.process.stdout
        try:
            while True:
                head = await stream.readuntil(b"\r\n\r\n")
                headers = {key.strip().lower(): value for key, _, value in
                           (line.partition(b":") for line in head.splitlines())}
                length = int(headers[b"content-length"])
                if not 0 < length <= 8 * 1024 * 1024:
                    raise ValueError("LSP 消息长度异常")
                msg = json.loads(await stream.readexactly(length))
                method, number = msg.get("method"), msg.get("id")
                params = msg.get("params") or {}
                if not method:
                    future = self.pending.get(number)
                    if future is not None and not future.done():
                        future.set_result(msg)
                elif number is not None:
                    # No edit application, command execution or arbitrary file reads.
                    if method == "workspace/configuration":
                        await self._send(id=number, result=[None] * len(params.get("items", [])))
                    elif method == "workspace/workspaceFolders":
                        await self._send(id=number, result=self.folders)
                    elif method in ("window/workDoneProgress/create", "client/registerCapability",
                                    "client/unregisterCapability", "window/showMessageRequest"):
                        await self._send(id=number, result=None)
                    else:
                        await self._send(id=number, error={"code": -32601, "message": "Unsupported client method"})
                elif method == "experimental/serverStatus" and params.get("quiescent") is True:
                    self.index_ready.set()
                elif method == "textDocument/publishDiagnostics":
                    buffer = self.documents.get(file_path(params["uri"]))
                    if (buffer and params.get("version") in (None, buffer.version)
                            and isinstance(params.get("diagnostics"), list)):
                        buffer.diagnostics = params["diagnostics"]
                        buffer.ready.set()
        except (OSError, ValueError, TypeError, AttributeError, KeyError, EOFError, asyncio.LimitOverrunError):
            # Surface failures to the active caller. The next call starts a new server.
            pass
        finally:
            self.index_ready.set()
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(RuntimeError("语言服务器断开或返回无效消息。"))
            for buffer in self.documents.values():
                buffer.ready.set()

    async def call(self, method: str, params=None):
        if self.reader is None or self.reader.done():
            raise RuntimeError("语言服务器已断开。")
        self.sequence += 1
        number = self.sequence
        future = asyncio.get_running_loop().create_future()
        self.pending[number] = future
        try:
            await self._send(id=number, method=method, params=params)
            msg = await future
        finally:
            self.pending.pop(number, None)
        if "error" in msg:
            error = msg["error"]
            raise ValueError(f"LSP {method} 失败 ({error.get('code')})：{str(error.get('message'))[:240]}")
        return msg["result"]

    async def start(self):
        self.process = await asyncio.create_subprocess_exec(
            *self.command, cwd=self.root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self.reader = asyncio.create_task(self._read())
        result = await self.call("initialize", {
            "processId": os.getpid(), "rootUri": self.root.as_uri(), "workspaceFolders": self.folders,
            "capabilities": {
                "experimental": {"serverStatusNotification": True},
                "general": {"positionEncodings": ["utf-16"]},
                "workspace": {"workspaceFolders": True, "configuration": True},
                "textDocument": {"publishDiagnostics": {"versionSupport": True}, "diagnostic": {},
                                 "hover": {"contentFormat": ["plaintext", "markdown"]}},
            },
        })
        self.capabilities = result["capabilities"]
        if (result.get("serverInfo") or {}).get("name") != "rust-analyzer":
            self.index_ready.set()
        if self.capabilities.get("positionEncoding", "utf-16") != "utf-16":
            raise ValueError("语言服务器未采用 UTF-16 位置编码。")
        await self._send(method="initialized", params={})

    async def wait_for_index(self, timeout: float) -> None:
        # rust-analyzer can return a successful empty list before Cargo loads.
        if not self.index_ready.is_set():
            try:
                await asyncio.wait_for(self.index_ready.wait(), timeout)
            except asyncio.TimeoutError:
                raise IndexPending("Rust 工作区仍在索引，稍后重查或先使用 grep。") from None
        if not self.reader or self.reader.done():
            raise RuntimeError("语言服务器已断开。")

    async def sync(self, path: Path, language: str, text: str):
        previous = self.documents.get(path)
        if previous and previous.text == text:
            return
        version = previous.version + 1 if previous else 1
        self.documents[path] = Buffer(text, version)
        document = {"uri": path.as_uri(), "version": version}
        if previous is None:
            await self._send(method="textDocument/didOpen", params={
                "textDocument": {**document, "languageId": language, "text": text},
            })
        else:
            sync = self.capabilities.get("textDocumentSync", 1)
            kind = sync.get("change", 1) if isinstance(sync, dict) else sync
            change = {"text": text}
            if kind == 2:
                end = {"line": previous.text.count("\n"),
                       "character": len(previous.text.rsplit("\n", 1)[-1].encode("utf-16-le")) // 2}
                change["range"] = {"start": {"line": 0, "character": 0}, "end": end}
            await self._send(method="textDocument/didChange", params={
                "textDocument": document, "contentChanges": [change],
            })
            if isinstance(sync, dict) and sync.get("save"):
                save = sync["save"]
                params = {"textDocument": {"uri": path.as_uri()}}
                if isinstance(save, dict) and save.get("includeText"):
                    params["text"] = text
                await self._send(method="textDocument/didSave", params=params)

    async def diagnostics(self, path: Path) -> list:
        if isinstance(self.capabilities.get("diagnosticProvider"), dict):
            result = await self.call("textDocument/diagnostic", {"textDocument": {"uri": path.as_uri()}})
            return result["items"]
        buffer = self.documents[path]
        if not self.reader or self.reader.done():
            raise RuntimeError("语言服务器已断开。")
        try:
            await asyncio.wait_for(buffer.ready.wait(), 8)
        except asyncio.TimeoutError:
            raise ValueError("未收到该文件的诊断，无法确认是否有错误。") from None
        if self.reader.done():
            raise RuntimeError("语言服务器已断开。")
        return buffer.diagnostics

    async def close(self):
        process = self.process
        if process is None:
            return
        try:
            if process.returncode is None and self.reader and not self.reader.done() and not self.pending:
                with suppress(Exception):
                    await asyncio.wait_for(self.call("shutdown"), 1)
                    await asyncio.wait_for(self._send(method="exit"), 1)
                    await asyncio.wait_for(process.wait(), 1)
        finally:
            if process.returncode is None:
                await stop_process(process)
            if process.stdin:
                process.stdin.close()
            if self.reader:
                self.reader.cancel()
                await asyncio.gather(self.reader, return_exceptions=True)
            if process.stdout:
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(process.stdout.read(), 1)
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(process.wait(), 1)
            self.process = None
            self.documents.clear()
