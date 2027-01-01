"""Local, on-demand source navigation and diagnostics."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ...agent.types import ToolExecutionResult
from ...ai.types import TextContent, ToolDefinition
from .lsp_client import IndexPending, LanguageServer, file_path
from .paths import resolve_to_cwd

LANGUAGES = {".py": "python", ".pyi": "python", ".ts": "typescript", ".tsx": "typescriptreact",
             ".mts": "typescript", ".cts": "typescript", ".js": "javascript", ".jsx": "javascriptreact",
             ".mjs": "javascript", ".cjs": "javascript", ".rs": "rust", ".go": "go",
             ".c": "c", ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".h": "cpp", ".hpp": "cpp"}
MAX_FILE = 1024 * 1024


class LspArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["definition", "references", "hover", "diagnostics"]
    path: str = Field(min_length=1, description="Source file inside the project.")
    line: Optional[int] = Field(None, ge=1, description="1-based line. Omit for diagnostics.")
    column: Optional[int] = Field(None, ge=1, description="1-based UTF-16 column. Omit for diagnostics.")
    limit: int = Field(20, ge=1, le=50)


def _executable(name: str, root: Path) -> Optional[str]:
    # Do not implicitly search the working directory for executables on Windows.
    candidate = Path(name)
    if candidate.is_absolute():
        return str(candidate) if candidate.is_file() else None
    if candidate.name != name or not name:
        return None
    if os.name == "nt" and not name.lower().endswith(".exe"):
        name += ".exe"
    for entry in os.get_exec_path():
        folder = Path(entry.strip('"'))
        if not folder.is_absolute():
            continue
        path = folder / name
        if path.is_file() and os.access(path, os.X_OK) and not path.resolve().is_relative_to(root):
            return str(path)
    return None


def discover(root: Path, configured: dict[str, list[str]]) -> dict[str, tuple[str, ...]]:
    commands = {}
    for language, args in configured.items():
        executable = _executable(args[0], root) if args else None
        if language not in LANGUAGES.values() or not executable or executable.lower().endswith((".cmd", ".bat")):
            raise ValueError(f"请检查 lsp.servers 中 {language} 的语言标识和可执行文件。")
        commands[language] = (executable, *args[1:])
    # Some PATH entries (notably rustup shims) exist without an installed
    # server. Probe known version commands without starting a project analysis.
    # pyright-langserver has no version command; initialize it on first use.
    for languages, name, args, probe in (
        (("python",), "pyright-langserver", ("--stdio",), None),
        (("python",), "pylsp", (), "--version"),
        (("typescript",), "typescript-language-server", ("--stdio",), "--version"),
        (("rust",), "rust-analyzer", (), "--version"),
        (("go",), "gopls", (), "version"),
        (("c", "cpp"), "clangd", (), "--version"),
    ):
        if all(language in commands for language in languages):
            continue
        executable = _executable(name, root)
        if not executable:
            continue
        if probe:
            try:
                subprocess.run(
                    [executable, probe], cwd=root, check=True, timeout=3,
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    env={**os.environ, "RUSTUP_AUTO_INSTALL": "0"},
                )
            except (OSError, subprocess.SubprocessError):
                continue
        for language in languages:
            commands.setdefault(language, (executable, *args))
    for language in ("typescriptreact", "javascript", "javascriptreact"):
        if "typescript" in commands:
            commands.setdefault(language, commands["typescript"])
    return commands


def _read(path: Path) -> str:
    if not path.is_file():
        raise ValueError("请指定项目内的源文件。")
    with path.open("rb") as stream:
        data = stream.read(MAX_FILE + 1)
    if len(data) > MAX_FILE or b"\0" in data:
        raise ValueError("LSP 只接受不超过 1 MiB 的 UTF-8 源文件。")
    return data.decode("utf-8-sig").replace("\r\n", "\n")


def _rust_root(root: Path, path: Path) -> Path:
    # A CLI opened above a checkout can contain a workspace and nested crates.
    for folder in reversed(path.parents):
        if not folder.is_relative_to(root):
            continue
        if (folder / "Cargo.toml").is_file() or (folder / "rust-project.json").is_file():
            return folder
    return root


def _position(args: LspArgs, text: str) -> dict:
    if args.line is None or args.column is None:
        raise ValueError("请提供从 1 开始的 line 和 column。")
    lines = text.split("\n")
    row, col = args.line - 1, args.column - 1
    if row >= len(lines) or col * 2 > len(lines[row].encode("utf-16-le")):
        raise ValueError("位置超出文件，请先读取当前代码。")
    return {"line": row, "character": col}


def _stale(server: LanguageServer, path: Path) -> bool:
    # An open document shadows its on-disk copy. Reset the server when another
    # tool has changed an open dependency since the previous request.
    if server.reader and server.reader.done():
        return True
    if len(server.documents) >= 16 and path not in server.documents:
        return True
    try:
        return any(other.resolve() != other or _read(other) != buffer.text
                   for other, buffer in server.documents.items() if other != path)
    except (ValueError, OSError):
        return True


def _start(span: dict) -> dict:
    pos = span["start"]
    return {"line": pos["line"] + 1, "column": pos["character"] + 1}


def _hover(value) -> str:
    if isinstance(value, list):
        return "\n".join(_hover(item) for item in value)
    if isinstance(value, dict):
        return str(value.get("value") or "")
    return str(value or "")


class LspTool:
    name = "lsp"

    def __init__(self, root: Path, commands: dict[str, tuple[str, ...]], *, auto_diagnostics: bool = True):
        self.root = root.resolve()
        self.auto_diagnostics = auto_diagnostics
        self.commands = commands
        self.servers: dict[tuple[str, ...], LanguageServer] = {}
        self.lock = asyncio.Lock()
        self.description = (
            "Local code intelligence: find definition, references, hover (types and signatures) "
            "or file diagnostics. "
            "Use 1-based lines and UTF-16 columns. Supported: " + ", ".join(sorted(commands))
        )

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(name=self.name, description=self.description, parameters=LspArgs.model_json_schema())

    async def close(self):
        async with self.lock:
            await asyncio.gather(*(server.close() for server in self.servers.values()))
            self.servers.clear()

    async def _query(self, server: LanguageServer, path: Path, language: str, text: str, args: LspArgs,
                     full_diagnostics: bool) -> dict:
        position = None if args.action == "diagnostics" else _position(args, text)
        if server.process is None:
            await server.start()
        await server.sync(path, language, text)
        await server.wait_for_index(3 if full_diagnostics else 18)
        if args.action == "diagnostics":
            diagnostics = await server.diagnostics(path)
            items = []
            for diag in diagnostics if full_diagnostics else diagnostics[:args.limit]:
                message = str(diag["message"])
                items.append({**_start(diag["range"]), "severity": {1: "error", 2: "warning", 3: "info", 4: "hint"}
                              .get(diag.get("severity"), "unknown"), "message": message if full_diagnostics else message[:400],
                              "code": str(diag.get("code", ""))[:64]})
            return {"diagnostics": items, "total": len(diagnostics)}
        params = {"textDocument": {"uri": path.as_uri()}, "position": position}
        if args.action == "references":
            params["context"] = {"includeDeclaration": True}
        result = await server.call("textDocument/" + args.action, params)
        if args.action == "hover":
            return {"hover": _hover((result or {}).get("contents"))[:5000]}
        locations = []
        matches = result if isinstance(result, list) else [result] if result else []
        for item in matches:
            target = file_path(item.get("uri") or item["targetUri"])
            if target is None or not target.is_relative_to(self.root):
                continue
            relative = target.relative_to(self.root)
            if ".." in relative.parts or not target.resolve().is_relative_to(self.root):
                continue
            locations.append({"path": relative.as_posix(), **_start(item.get("range") or item["targetSelectionRange"])})
            if len(locations) >= args.limit:
                break
        return {"locations": locations, "total_including_external": len(matches)}

    async def execute(self, tool_call_id: str, arguments: dict[str, JsonValue], *,
                      full_diagnostics: bool = False) -> ToolExecutionResult:
        args = LspArgs.model_validate(arguments)
        path = resolve_to_cwd(args.path, self.root)
        if not path.is_relative_to(self.root):
            raise ValueError("LSP 文件必须在当前项目内。")
        language = LANGUAGES.get(path.suffix.lower())
        if not language or language not in self.commands:
            raise ValueError("该文件没有可用的语言服务器，请检查 lsp.servers。")
        command = self.commands[language]
        async with self.lock:
            text = await asyncio.to_thread(_read, path)
            root = await asyncio.to_thread(_rust_root, self.root, path) if language == "rust" else self.root
            server = self.servers.get(command)
            if server and (server.root != root or await asyncio.to_thread(_stale, server, path)):
                await server.close()
                self.servers.pop(command)
                server = None
            if server is None:
                server = self.servers[command] = LanguageServer(root, command)
            try:
                data = await asyncio.wait_for(self._query(server, path, language, text, args, full_diagnostics), 25)
                if path.resolve() != path or await asyncio.to_thread(_read, path) != text:
                    raise ValueError("查询期间文件发生变化，请重新查询。")
            except IndexPending:
                raise
            except BaseException as exc:
                self.servers.pop(command)
                await server.close()
                if isinstance(exc, asyncio.TimeoutError):
                    raise ValueError("LSP 请求超时，已关闭服务器，下次查询将重新启动。") from None
                raise
        payload = {"action": args.action, "path": path.relative_to(self.root).as_posix(), **data}
        return ToolExecutionResult(content=[TextContent(text=json.dumps(payload, ensure_ascii=False))])
