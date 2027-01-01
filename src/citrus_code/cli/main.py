"""Parse CLI options and assemble providers, tools, storage, and terminal UI."""
from typing import Optional, Union

import argparse
import asyncio
import os
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import httpx

from ..ai.providers.fake import FakeProvider
from ..coding.coding_session import CodingSession
from ..coding.ask_user import AskUserTool
from ..coding.project_context import load_project_context
from ..coding.session import SessionManager
from ..coding.session.manager import CONTINUABLE_TASK_STATES
from ..coding.session.recovery import recover_interrupted_task, recover_pending_tools
from ..coding.extensions import ExtensionPreferences
from ..coding.mcp import MCPManager
from ..coding.skills import SkillManager
from ..coding.memory import MemoryStore, RecallTool, RememberTool, MARKER, END_MARKER
from ..coding.memory_review import MemoryReview
from ..ai.types import SystemMessage
from ..coding.subagent import DelegateTool
from ..coding.agent_control import AgentControlTool
from ..coding.tools import DEFAULT_CODING_TOOLS, READ_ONLY_TOOLS
from ..coding.tools.web import WebFetch, WebSearch
from ..coding.tools.lsp import LspTool, discover
from ..coding.workspace import SharedWorkspace
from ..settings import SettingsStore
from .models import ModelController
from .process_guard import supervise_cli_processes
from .prompts import build_system_prompt
from .render import Console
from .session_files import (
    LaunchSettings,
    ShellName,
    load_settings,
    save_settings,
    session_lease,
    session_paths,
    scan_sessions,
)
from .terminal import InteractiveTerminal, ResumeRequest, cancel_on_sigint, run_turn


@dataclass(frozen=True)
class Options:
    prompt: Optional[str]
    cwd: Optional[Path]
    session_dir: Optional[Path]
    resume: Optional[str]
    sessions: bool
    fake: bool
    shell: Optional[ShellName]
    tools: Optional[str]
    model: Optional[str]
    max_turns: Optional[int]
    max_output_tokens: int
    model_timeout: int
    verbose: bool
    config: Optional[Path]
    init_config: bool
    provider: Optional[str]
    continue_after_resume: bool = False


def positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须是大于 0 的整数")
    return number


def parse_options(argv: Optional[list[str]]) -> Options:
    parser = argparse.ArgumentParser(
        prog="citrus",
        description="Python coding agent；不传任务进入交互模式，传入任务则单次运行。",
    )
    parser.add_argument("prompt", nargs="?", help="单次任务；多词任务请用引号包裹")
    parser.add_argument("--cwd", type=Path, help="工作目录；恢复时默认使用会话原目录")
    parser.add_argument("--session-dir", type=Path, help="会话目录，默认 <工作目录>/.citrus-code/sessions")
    parser.add_argument("--resume", nargs="?", const="latest", metavar="FILE", help="恢复指定 JSONL 文件；省略路径时恢复当前会话目录中最近的文件")
    parser.add_argument("--sessions", action="store_true", help="列出当前会话目录的文件并退出")
    parser.add_argument("--fake", action="store_true", help="离线固定文字响应，不调用远程模型")
    parser.add_argument("--shell", choices=("bash", "powershell"), help="新会话的命令工具；Windows 默认 powershell，其他平台默认 bash")
    parser.add_argument("--tools", choices=("coding", "read-only", "all"), help="新会话的工具组合，默认 coding")
    parser.add_argument("--model", help="模型 ID；恢复时须与会话记录匹配")
    parser.add_argument("--provider", help="配置文件中的供应商 ID；也可直接使用 --model 供应商/模型ID")
    parser.add_argument("--config", type=Path, help="指定 JSON 模型配置文件，替代默认配置路径")
    parser.add_argument("--init-config", action="store_true", help="创建示例模型配置后退出；不覆盖已有文件")
    parser.add_argument("--max-turns", type=positive_integer, help="本次运行的模型调用轮数上限，默认不限制")
    parser.add_argument(
        "--max-output-tokens", type=positive_integer, default=131072,
        help="每次模型调用的输出上限，默认 131072，仍受模型配置上限约束；思考和工具参数也计入",
    )
    parser.add_argument(
        "--model-timeout", type=positive_integer, default=300,
        help="等待模型响应数据的最长空闲时间（秒），默认 300；不是整项任务的总时限",
    )
    parser.add_argument("--verbose", action="store_true", help="同时打印成功工具调用的完整返回文字")
    args = parser.parse_args(argv)
    if args.sessions and (args.prompt is not None or args.resume is not None):
        parser.error("--sessions 请单独使用，可搭配 --cwd 和 --session-dir")
    prompt = args.prompt
    if not args.sessions and not args.init_config and prompt is None:
        if not sys.stdin.isatty():
            prompt = sys.stdin.read().strip()
            if not prompt:
                parser.error("标准输入为空；请传入任务或在终端中启动交互模式")
        elif not sys.stdout.isatty():
            parser.error("交互模式需要终端输出；重定向输出时请传入单次任务")
    if prompt is not None and not prompt.strip():
        parser.error("任务不能为空")
    return Options(
        prompt, args.cwd, args.session_dir, args.resume, args.sessions, args.fake,
        args.shell, args.tools, args.model, args.max_turns, args.max_output_tokens,
        args.model_timeout, args.verbose, args.config, args.init_config, args.provider,
    )


def choose_tools(options: Options, default_shell: Optional[ShellName] = None) -> LaunchSettings:
    shell: ShellName = options.shell or default_shell or ("powershell" if os.name == "nt" else "bash")
    if shell == "powershell" and os.name != "nt":
        raise ValueError("当前内置 powershell 工具只支持 Windows")
    if options.tools == "read-only":
        names = list(READ_ONLY_TOOLS)
    elif options.tools == "all":
        names = list(DEFAULT_CODING_TOOLS)
        if os.name == "nt":
            names.append("powershell")
    else:
        names = [shell if name == "bash" else name for name in DEFAULT_CODING_TOOLS]
    return LaunchSettings(shell=shell, tools=names)


def list_sessions(directory: Path) -> None:
    paths = session_paths(directory)
    print(f"会话目录：{directory}")
    if not paths:
        print("没有保存的会话。")
    for path in paths:
        modified = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
        print(f"{modified}  {path}")


async def _run_application_once(options: Options) -> Union[int, ResumeRequest]:
    launch_cwd = (options.cwd or Path.cwd()).expanduser().resolve()
    if not launch_cwd.is_dir():
        raise NotADirectoryError(f"工作目录不存在：{launch_cwd}")
    if options.init_config:
        store = SettingsStore(launch_cwd, options.config)
        try:
            path = store.initialize()
        except FileExistsError:
            print(f"配置已存在，保留原文件：{store.path}")
            return 0
        print(f"已创建配置：{path}\n请填写 api_key；运行 citrus 后可输入 /model 选择模型。")
        return 0
    directory = (
        options.session_dir.expanduser().resolve()
        if options.session_dir is not None
        else launch_cwd / ".citrus-code" / "sessions"
    )
    if options.sessions:
        list_sessions(directory)
        return 0

    recent, last_model = [], None
    if options.resume is None and options.prompt is None:
        recent, last_model = scan_sessions(directory, cwd=launch_cwd)

    console = Console(options.verbose, max_output_tokens=options.max_output_tokens)
    async with AsyncExitStack() as resources:
        if options.resume is not None:
            if options.resume == "latest":
                paths = session_paths(directory)
                if not paths:
                    raise FileNotFoundError(f"没有可以恢复的会话：{directory}")
                path = paths[0]
            else:
                path = Path(options.resume).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"会话文件不存在：{path}")
            resources.enter_context(session_lease(path))
            manager = SessionManager.load(path)
            cwd = Path(manager.header.cwd).expanduser().resolve()
            if options.cwd is not None and launch_cwd != cwd:
                raise ValueError(f"--cwd 与会话原工作目录不一致：{cwd}")
            if not cwd.is_dir():
                raise NotADirectoryError(f"会话原工作目录不存在：{cwd}")
            stored_settings = load_settings(path)
            if stored_settings is not None:
                requested = choose_tools(options, default_shell=stored_settings.shell)
                if options.shell is not None and requested.shell != stored_settings.shell:
                    raise ValueError("恢复时沿用原命令工具；更换工具请创建新会话")
                if options.tools is not None and requested.tools != stored_settings.tools:
                    raise ValueError("恢复时沿用原工具组合；更换工具请创建新会话")
                settings = stored_settings
            else:
                settings = choose_tools(options)
                console.note("[恢复] 此会话没有 CLI 工具配置，使用当前选择的工具组合。")
        else:
            cwd = launch_cwd
            manager = SessionManager(cwd)
            path = directory / f"{manager.header.id}.jsonl"
            settings = choose_tools(options)
            resources.enter_context(session_lease(path))

        context_files = load_project_context(cwd)
        extensions = ExtensionPreferences(cwd)
        skills = SkillManager(cwd, extensions)
        mcp = MCPManager(cwd, extensions, read_only=set(settings.tools) == set(READ_ONLY_TOOLS))
        resources.push_async_callback(mcp.close)
        await mcp.refresh()
        context = manager.build_context()
        fake = options.fake or context.provider == "fake"
        fake_provider = FakeProvider(
            chunks=["这是离线模拟回答。", "当前入口已连接事件流、", "会话保存和消息队列。",
                    "模拟模型只输出预设文字，", "不会执行你的编程任务。\n"],
            delay_seconds=0.25,
        )
        client = await resources.enter_async_context(httpx.AsyncClient(
            timeout=httpx.Timeout(connect=30.0, read=options.model_timeout, write=120.0, pool=30.0),
        ))
        models = ModelController(
            SettingsStore(cwd, options.config), client, cwd, settings.tools,
            context_files, options.max_output_tokens, fake_provider=fake_provider, skills=skills,
        )
        if fake:
            if context.provider not in (None, "fake"):
                raise ValueError("--fake 不能用于恢复真实模型会话")
            model = fake_provider.get_models()[0]
            if options.model is not None and options.model not in {model.id, "fake/" + model.id}:
                raise ValueError("离线模式的模型 ID 为 fake-text")
            provider = fake_provider
        elif last_model and options.model is None and options.provider is None:
            previous_provider, previous_id = last_model
            try:
                model = models.resolve(f"{previous_provider}/{previous_id}", provider_id=previous_provider)
                if model.id != previous_id:
                    raise ValueError("上次使用的模型已移除")
                provider = models.provider(model)
            except ValueError:
                model = models.resolve()
                provider = models.provider(model)
                console.note(f"上次使用的模型不可用，已切换到 {model.provider}/{model.id}。")
        else:
            reference = options.model or (f"{context.provider}/{context.model_id}" if context.provider else None)
            model = models.resolve(reference, provider_id=options.provider)
            provider = models.provider(model)

        memory = MemoryStore(cwd, sessions=path.parent)
        if options.resume is None:
            snapshot = memory.snapshot()
            models.memory_snapshot = MARKER + snapshot + END_MARKER
        else:
            for message in context.messages:
                if isinstance(message, SystemMessage) and isinstance(message.content, str) and MARKER in message.content:
                    models.memory_snapshot = MARKER + message.content.split(MARKER, 1)[1].rsplit(END_MARKER, 1)[0] + END_MARKER
                    break

        if context.provider is not None and (
            context.provider != model.provider or context.model_id != model.id
        ):
            raise ValueError("恢复时先使用会话记录的模型；进入 CLI 后可通过 /model 切换。")
        workspace = SharedWorkspace(cwd, settings.tools, powershell=models.powershell)
        builtin_tools = workspace.tools(include_patch=True)
        if options.prompt is None and not fake:
            builtin_tools.append(AskUserTool(console.questions.ask))
        builtin_tools.extend([RecallTool(memory), RecallTool(memory, sessions=True)])
        if set(settings.tools) != set(READ_ONLY_TOOLS):
            builtin_tools.append(RememberTool(memory, manager))
            if models.settings.lsp.enabled:
                commands = await asyncio.to_thread(discover, workspace.root, models.settings.lsp.servers)
                if commands:
                    lsp = LspTool(workspace.root, commands, auto_diagnostics=models.settings.lsp.auto_diagnostics)
                    resources.push_async_callback(lsp.close)
                    builtin_tools.append(lsp)
            if models.settings.web.enabled:
                key = models.settings.web.tavily_api_key
                builtin_tools.append(WebFetch(key, proxy=models.settings.web.proxy))
                if key.get_secret_value().strip():
                    builtin_tools.append(WebSearch(key, proxy=models.settings.web.proxy))
        tools = builtin_tools + mcp.tools
        # Persist only the selected workspace tools. Recompute optional local
        # capabilities on resume and keep them in the prompt across model switches.
        models.tool_names = [t.name for t in builtin_tools if not isinstance(t, (WebFetch, WebSearch))]
        system_prompt = build_system_prompt(
            cwd, models.tool_names, context_files,
            powershell=models.powershell,
            model_id=f"{model.provider}/{model.id}", supports_images=model.supports_images,
        ) + models.memory_snapshot
        if options.resume is None:
            manager.save(path)
            save_settings(path, settings)

        recovered = recover_pending_tools(manager)
        interrupted = recover_interrupted_task(manager) if options.resume is not None else False
        session = CodingSession(
            provider=provider, model=model, tools=tools, session_manager=manager,
            system_prompt=system_prompt,
            hooks=models.hooks(model),
            options=models.options(model),
            max_turns=options.max_turns, durable_shells=True, defer_mcp=True,
            workspace=workspace,
        )
        if not fake:
            session.memory_review = MemoryReview(session)
            resources.push_async_callback(session.memory_review.close)
            if options.resume is not None:
                session.memory_review.schedule()
        session.subagents.listener = console.child_changed
        builtin_tools.extend([DelegateTool(session, cwd, context_files), AgentControlTool(session.subagents)])
        session.replace_tools(builtin_tools + mcp.tools)
        console.set_model(model, models.options(model).max_output_tokens)
        current_task = manager.current_task()
        if current_task is not None and current_task[1] in CONTINUABLE_TASK_STATES:
            resume_hint = "任务已停止，输入 /continue 继续。"
        elif recent and recent[0].can_continue:
            resume_hint = ("上次任务已手动停止，输入 /continue 继续。"
                           if recent[0].task_status == "aborted" else "发现未完成任务，输入 /continue 继续。")
        else:
            resume_hint = ""
        console.welcome(
            cwd, model,
            fake=fake, resumed=options.resume is not None, interactive=options.prompt is None,
            resume_hint=resume_hint,
        )
        if recovered:
            console.note(f"[恢复] 已处理 {recovered} 个缺少结果的工具调用，请检查恢复内容。")
        if interrupted:
            console.note("[恢复] 上次任务中断；请检查实际状态后继续。")
        if current_task is not None and current_task[1] in CONTINUABLE_TASK_STATES:
            console.note("输入 /history 查看对话，或输入 /continue 继续上次任务。")
        elif resume_hint:
            console.note(resume_hint)
        if options.resume is not None and manager.header.version == 1:
            console.note("[恢复] 旧版会话继续使用原格式，不记录任务状态和工具执行意图。")
        for diagnostic in skills.diagnostics:
            console.note(f"[Skill] {diagnostic}")
        for name, status in mcp.status.items():
            if status.startswith("连接失败"):
                console.note(f"[MCP] {name}：{status}；可用 /mcp reload 重试。")
        if options.prompt is not None:
            with cancel_on_sigint(session, console):
                outcome = await run_turn(
                    session, console, skills.expand_mentions(options.prompt), display_text=options.prompt,
                )
            return outcome.exit_code
        return await InteractiveTerminal(
            session, console, models=models, skills=skills, mcp=mcp, builtin_tools=builtin_tools,
            restore_transcript=options.resume is not None,
            continue_after_resume=options.continue_after_resume,
        ).run()


async def run_application(options: Options) -> int:
    while True:
        result = await _run_application_once(options)
        if isinstance(result, ResumeRequest):
            options = replace(options, resume=str(result.path), continue_after_resume=result.continue_task)
            continue
        return result


def main(argv: Optional[list[str]] = None) -> int:
    try:
        options = parse_options(argv)
        try:
            supervise_cli_processes()
        except OSError as exc:
            print(f"citrus: 无法启用 Windows 进程监管，强制退出时可能残留外部进程：{exc}", file=sys.stderr)
        return asyncio.run(run_application(options))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"citrus: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
