"""Assemble configured providers and switch the current coding session."""

from collections.abc import Iterator
from pathlib import Path
from typing import Optional

import httpx

from ..ai.provider import Provider
from ..ai.model_limits import is_deepseek_v4, parse_window
from ..ai.providers.anthropic_messages import AnthropicProvider
from ..ai.providers.openai_compatible import OpenAICompatibleProvider
from ..ai.types import ModelOptions, ModelSpec
from ..coding.coding_session import CodingSession
from ..coding.context_hooks import SystemPromptHooks
from ..coding.project_context import ProjectContextFile
from ..coding.skill_hooks import SkillHooks
from ..coding.skills import SkillManager
from ..coding.tools.powershell_runtime import resolve_powershell
from ..agent.hooks import AgentHooks
from ..settings import SettingsStore, provider_credentials
from .prompts import build_system_prompt
from .theme import clean_text, format_context_window


class ModelController:
    def __init__(
        self, store: SettingsStore, client: httpx.AsyncClient,
        cwd: Path, tool_names: list[str], context_files: list[ProjectContextFile],
        max_output_tokens: int, *, fake_provider: Optional[Provider] = None,
        skills: Optional[SkillManager] = None,
    ) -> None:
        self.store, self.client = store, client
        self.cwd, self.tool_names, self.context_files = cwd, tool_names, context_files
        self.max_output_tokens = max_output_tokens
        self.fake_provider = fake_provider
        self.skills = skills
        self.settings = store.load()
        self.powershell = resolve_powershell(self.settings.powershell_path) if "powershell" in tool_names else None
        self.effort = "max"
        self.memory_snapshot = ""

    def effort_for(self, model: ModelSpec) -> Optional[str]:
        if model.api == "chat-completions" and is_deepseek_v4(model.id):
            return self.effort
        return None

    def set_effort(self, model: ModelSpec, effort: str) -> None:
        if self.effort_for(model) is None:
            raise ValueError("当前模型尚未适配思考强度设置。")
        if effort not in {"low", "high", "max"}:
            raise ValueError("用法：/effort low|high|max")
        self.effort = effort

    def reload(self) -> None:
        self.settings = self.store.load()

    def choices(self, prefix: str, current: ModelSpec) -> Iterator[tuple[str, str, str]]:
        provider_id, slash, query = prefix.partition("/")
        if not slash:
            for name, provider in self.settings.providers.items():
                label = " ".join(clean_text(provider.name or name).split())
                if prefix.casefold() not in f"{name} {label}".casefold():
                    continue
                detail = f"{len(provider.models)} 个模型"
                if name == current.provider:
                    detail += " · 当前"
                if not provider.has_credentials:
                    detail += " · 缺少 " + (provider.api_key_env or "密钥")
                if label.casefold() != name.casefold():
                    label += f" ({name})"
                yield name + "/", label + "  ›", detail
            if self.fake_provider and "fake".startswith(prefix.lower()):
                yield "fake/", "Fake  ›", "离线固定响应"
            if not prefix:
                yield "+", "+ 添加供应商", "官方接口或中转站"
                yield "+newapi", "+ 导入 New API", "粘贴连接信息，获取模型列表"
            return
        if provider_id == "fake" and self.fake_provider:
            models = self.fake_provider.get_models()
        elif provider_id in self.settings.providers:
            models = [m for m in self.settings.model_specs() if m.provider == provider_id]
        else:
            return
        for model in models:
            if query.casefold() not in f"{model.id} {model.name}".casefold():
                continue
            label = " ".join(clean_text(model.name or model.id).split())
            if label != model.id:
                label += f" ({model.id})"
            detail = format_context_window(model.context_window) if model.context_window else "离线"
            if model.supports_images:
                detail += " · 图片"
            if provider_id == current.provider and model.id == current.id:
                detail += " · 当前"
            yield f"{provider_id}/{model.id}", label, detail
        if not query and provider_id != "fake":
            yield "+/" + provider_id, "+ 添加模型", "输入模型 ID"

    def resolve(self, reference: Optional[str] = None, *, provider_id: Optional[str] = None) -> ModelSpec:
        if self.fake_provider is not None and (provider_id == "fake" or reference in {"fake/fake-text", "fake-text"}):
            return self.fake_provider.get_models()[0]
        if not self.settings.providers:
            raise ValueError(f"尚未配置模型。运行 citrus --init-config，然后编辑 {self.store.path}。")
        return self.settings.resolve(reference, provider_id=provider_id)

    def provider(self, model: ModelSpec) -> Provider:
        if model.provider == "fake" and self.fake_provider is not None:
            return self.fake_provider
        config = self.settings.providers[model.provider]
        api_key, headers = provider_credentials(config)
        models = [item for item in self.settings.model_specs() if item.provider == model.provider]
        if config.api == "anthropic-messages":
            return AnthropicProvider(
                self.client, models, api_key, provider_id=model.provider, name=config.name,
                auth_type=config.auth_type, headers=headers, extra_body=config.extra_body,
            )
        return OpenAICompatibleProvider(
            self.client, models, api_key, provider_id=model.provider, name=config.name,
            auth_type=config.auth_type, headers=headers, extra_body=config.extra_body,
            include_usage=config.include_usage, max_tokens_field=config.max_tokens_field,
            reasoning_effort=self.effort_for,
        )

    def options(self, model: ModelSpec) -> ModelOptions:
        limit = min(self.max_output_tokens, model.max_output_tokens or self.max_output_tokens)
        if model.context_window:
            # Automatic compaction allows up to 60% of the window as input.
            limit = min(limit, max(1, model.context_window * 2 // 5))
        return ModelOptions(max_output_tokens=limit)

    def set_window(self, value: str, session: CodingSession) -> ModelSpec:
        model = session.model
        if model.provider == "fake":
            raise ValueError("请先选择已配置的模型。")
        if session.is_running or session.has_queued_messages():
            raise ValueError("请等待当前任务结束并清空排队消息后再设置上下文窗口。")
        tokens = None if value.lower() == "auto" else parse_window(value)
        self.store.set_window(model.provider, model.id, tokens)
        return self.select(f"{model.provider}/{model.id}", session)

    def hooks(self, model: ModelSpec) -> AgentHooks:
        base = SystemPromptHooks(build_system_prompt(
            self.cwd, self.tool_names, self.context_files,
            powershell=self.powershell,
            model_id=f"{model.provider}/{model.id}", supports_images=model.supports_images,
        ) + self.memory_snapshot)
        return SkillHooks(base, self.skills) if self.skills is not None else base

    def select(self, reference: str, session: CodingSession) -> ModelSpec:
        self.reload()
        model = self.resolve(reference)
        session.switch_model(self.provider(model), model, options=self.options(model), hooks=self.hooks(model))
        return model
