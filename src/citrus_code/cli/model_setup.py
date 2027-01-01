"""Local provider setup inside the existing terminal, outside the conversation."""

import asyncio
import os
import re
from urllib.parse import urlsplit

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import DummyHistory
from prompt_toolkit.utils import is_dumb_terminal

from ..credentials import protect_key
from .models import ModelController
from .newapi import discover_models, normalize_base, parse_connection


async def configure_models(prompt: PromptSession[str], controller: ModelController, provider_id: str) -> str:
    controller.reload()
    connection = None
    buffer = prompt.default_buffer
    original = (prompt.message, prompt.bottom_toolbar, prompt.completer, prompt.auto_suggest,
                prompt.placeholder, buffer.history)
    prompt.completer = prompt.auto_suggest = prompt.placeholder = None
    buffer.history = DummyHistory()
    prompt.bottom_toolbar = " Enter 确认   Esc 取消   只填写环境变量名，请勿粘贴密钥"

    async def ask(label: str, default: str = "") -> str:
        suffix = f" [{default}]" if default else ""
        question = FormattedText([("class:prompt", f" {label}{suffix} › ")])
        result = (await prompt.prompt_async(message=question)).strip()
        if not result and not default:
            raise ValueError("输入不能为空，未保存配置。")
        return result or default

    try:
        if provider_id == "+newapi":
            if is_dumb_terminal():
                raise ValueError("当前终端无法隐藏输入。请在 Windows Terminal 等交互终端中使用 /model import。")
            prompt.bottom_toolbar = " 输入已隐藏   Enter 解析   Esc 取消"
            prompt.is_password = True
            try:
                base, key = parse_connection(await ask("粘贴 New API 连接 JSON"))
            finally:
                buffer.reset()
                prompt.is_password = False
            connection = {"api": "chat-completions"}
            if os.name == "nt":
                prompt.bottom_toolbar = " 成功后保存到本机，密钥由当前 Windows 用户账户保护   Esc 取消"
            else:
                prompt.bottom_toolbar = " 只保存变量名   Esc 取消"
                variable = await ask("请输入存有此密钥的环境变量名")
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", variable) or os.getenv(variable) != key.get_secret_value():
                    raise ValueError("环境变量未设置或与导入的密钥不一致。")
                connection["api_key_env"] = variable
            while True:
                answer = await ask(f"向 {base}/models 发送密钥查询模型？y/n 或输入新地址", "n")
                if answer.lower().startswith(("https://", "http://")):
                    base = normalize_base(answer)
                    continue
                if answer.lower() not in ("y", "yes"):
                    raise ValueError("已取消导入。")
                try:
                    ids, windows = await asyncio.wait_for(discover_models(controller.client, base, key), timeout=15)
                    break
                except asyncio.TimeoutError:
                    problem = "获取模型列表超时。"
                except ValueError as exc:
                    problem = str(exc)
                retry = await ask(f"{problem}\n 输入新 API 地址，r 重试，n 退出", "n")
                if retry.lower() in ("n", "no"):
                    raise ValueError(problem + " 未保存配置。")
                if retry.lower() != "r":
                    base = normalize_base(retry)
            host = urlsplit(base).hostname or ""
            name = re.sub("[^a-zA-Z0-9_-]+", "-", host).strip("-") or "relay"
            provider_id = name
            index = 1
            while provider_id in controller.settings.providers or provider_id == "fake":
                index += 1
                provider_id = f"{name}-{index}"
            connection.update(name=host, base_url=base)
            if os.name == "nt":
                connection["api_key_dpapi"] = protect_key(key.get_secret_value(), base)
            controller.store.add_models(provider_id, ids, connection=connection, reported_windows=windows)
            return provider_id
        if not provider_id:
            provider_id = await ask("供应商 ID，例如 relay")
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", provider_id) or provider_id == "fake":
                raise ValueError("请使用字母、数字、下划线或连字符，fake 为保留名称。")
            if provider_id in controller.settings.providers:
                raise ValueError("供应商已存在，请进入该供应商选择「添加模型」。")
            protocol = await ask("接口协议  1 OpenAI 兼容   2 Anthropic Messages",
                                 "2" if provider_id.lower() == "anthropic" else "1")
            if protocol not in ("1", "2"):
                raise ValueError("协议请选择 1 或 2。")
            url = await ask("API 地址，请包含服务要求的 /v1 等前缀")
            parsed = urlsplit(url)
            if (parsed.scheme not in ("http", "https") or not parsed.hostname
                    or parsed.username is not None or parsed.query or parsed.fragment
                    or any(char.isspace() for char in url)):
                raise ValueError("请填写不含密钥、用户名和查询参数的 HTTP(S) 地址。")
            variable = await ask("密钥环境变量名", provider_id.upper().replace("-", "_") + "_API_KEY")
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", variable):
                raise ValueError("请输入环境变量名，例如 RELAY_API_KEY。")
            connection = {"api": "chat-completions" if protocol == "1" else "anthropic-messages",
                          "base_url": url, "api_key_env": variable}
        ids = [item.strip() for item in (await ask(f"{provider_id} 模型 ID，多个用逗号分隔")).replace("，", ",").split(",")]
        if not all(item and not any(c.isspace() for c in item) for item in ids):
            raise ValueError("模型 ID 不能为空或包含空白字符。")
        if connection:
            variable = connection["api_key_env"]
            state = "已设置" if os.getenv(variable, "").strip() else "未设置"
            summary = f"{provider_id} · {parsed.hostname} · {variable} {state}"
        else:
            summary = provider_id
        if (await ask(f"{summary} · 保存 {len(ids)} 个模型？y/n", "y")).lower() not in ("y", "yes"):
            raise ValueError("已取消添加。")
        controller.store.add_models(provider_id, ids, connection=connection)
        return provider_id
    finally:
        (prompt.message, prompt.bottom_toolbar, prompt.completer, prompt.auto_suggest,
         prompt.placeholder, buffer.history) = original
