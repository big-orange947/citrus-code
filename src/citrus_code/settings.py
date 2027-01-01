"""File-based application settings; credentials never enter session records."""

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, JsonValue, SecretStr, ValidationError, field_validator

from .ai.types import ModelSpec
from .ai.model_limits import is_deepseek_v4, resolve_window
from .credentials import unprotect_key


Api = Literal["chat-completions", "anthropic-messages"]
Auth = Literal["bearer", "x-api-key", "none"]


class ConfiguredModel(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    id: str = Field(min_length=1)
    name: Optional[str] = None
    context_window: Optional[int] = Field(default=None, ge=1024)
    reported_context_window: Optional[int] = Field(default=None, ge=1024)
    max_output_tokens: Optional[int] = Field(default=None, ge=1)
    supports_images: bool = False

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if value != value.strip() or any(character.isspace() for character in value):
            raise ValueError("Model ID must not contain whitespace")
        return value


class ProviderSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: Optional[str] = None
    api: Api = "chat-completions"
    base_url: str = Field(min_length=1)
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    api_key_env: Optional[str] = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    api_key_dpapi: Optional[SecretStr] = None
    auth: Optional[Auth] = None
    headers: dict[str, SecretStr] = Field(default_factory=dict)
    extra_body: dict[str, JsonValue] = Field(default_factory=dict)
    include_usage: bool = True
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    models: list[ConfiguredModel] = Field(min_length=1)

    @field_validator("base_url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("base_url must be an HTTP or HTTPS URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Put credentials in api_key/headers; base_url cannot contain credentials, query or fragment")
        return value.rstrip("/")

    @field_validator("models")
    @classmethod
    def unique_models(cls, value: list[ConfiguredModel]) -> list[ConfiguredModel]:
        if len({model.id for model in value}) != len(value):
            raise ValueError("Duplicate model ID in provider")
        return value

    @field_validator("extra_body")
    @classmethod
    def protect_context(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        if {"model", "messages", "tools", "stream", "system"}.intersection(value):
            raise ValueError("extra_body cannot replace model, messages, tools, stream or system")
        return value

    @property
    def auth_type(self) -> Auth:
        return self.auth or ("x-api-key" if self.api == "anthropic-messages" else "bearer")

    @property
    def has_credentials(self) -> bool:
        if self.auth_type == "none" or any(
            name.lower() in ("authorization", "x-api-key") and value.get_secret_value().strip()
            for name, value in self.headers.items()
        ):
            return True
        if self.api_key_env:
            return bool(os.getenv(self.api_key_env, "").strip())
        return bool(self.api_key_dpapi or self.api_key.get_secret_value().strip())


class WebSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    enabled: bool = True
    tavily_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    proxy: str = "auto"

    @field_validator("proxy")
    @classmethod
    def validate_proxy(cls, value: str) -> str:
        if value in ("auto", "direct"):
            return value
        parsed = urlsplit(value)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or not parsed.port
                or parsed.username is not None or parsed.password is not None or parsed.path not in ("", "/")
                or parsed.query or parsed.fragment or "\\" in value or any(c.isspace() for c in value)):
            raise ValueError("web.proxy 需要 auto、direct 或不含凭据的 HTTP(S) 代理地址和端口")
        return value


class LspSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    enabled: bool = True
    auto_diagnostics: bool = True
    servers: dict[str, list[str]] = Field(default_factory=dict)


class AppSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    default_model: Optional[str] = None
    powershell_path: Optional[str] = None
    web: WebSettings = Field(default_factory=WebSettings)
    lsp: LspSettings = Field(default_factory=LspSettings)
    providers: dict[str, ProviderSettings] = Field(default_factory=dict)

    @field_validator("providers")
    @classmethod
    def validate_providers(cls, value: dict[str, ProviderSettings]) -> dict[str, ProviderSettings]:
        if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name == "fake" for name in value):
            raise ValueError("Provider IDs must contain letters, digits, _ or -, and cannot be fake")
        return value

    def model_specs(self) -> list[ModelSpec]:
        specs = []
        for provider_id, provider in self.providers.items():
            for model in provider.models:
                window, source = resolve_window(model.id, model.context_window, model.reported_context_window)
                specs.append(ModelSpec(
                    id=model.id, name=model.name or model.id, provider=provider_id,
                    api=provider.api, base_url=provider.base_url,
                    context_window=window, window_source=source,
                    max_output_tokens=model.max_output_tokens or (131_072 if is_deepseek_v4(model.id) else 32_768),
                    supports_images=model.supports_images,
                ))
        return specs

    def resolve(self, reference: Optional[str] = None, *, provider_id: Optional[str] = None) -> ModelSpec:
        models = self.model_specs()
        requested = reference or self.default_model
        if reference is None and provider_id is not None and not any(
            model.provider == provider_id and requested in (model.id, f"{model.provider}/{model.id}") for model in models
        ):
            requested = next((f"{model.provider}/{model.id}" for model in models if model.provider == provider_id), None)
        if requested is None and models:
            requested = f"{models[0].provider}/{models[0].id}"
        qualified = [model for model in models if requested == f"{model.provider}/{model.id}"
                     and provider_id in (None, model.provider)]
        candidates = qualified or [
            model for model in models
            if requested == model.id
            and (provider_id is None or model.provider == provider_id)
        ]
        if len(candidates) != 1:
            raise ValueError("模型未配置或名称不唯一，请使用 /model 查看，并指定 供应商/模型ID。")
        return candidates[0]


def example_settings() -> dict[str, JsonValue]:
    return {
        "default_model": "deepseek/deepseek-flash",
        "web": {"enabled": True, "tavily_api_key": "", "proxy": "auto"},
        "providers": {
            "deepseek": {
                "name": "DeepSeek", "api": "chat-completions",
                "base_url": "https://api.deepseek.com", "api_key": "",
                "extra_body": {"thinking": {"type": "enabled"}, "reasoning_effort": "max"},
                "models": [{"id": "deepseek-flash", "name": "DeepSeek V4.1 Flash", "max_output_tokens": 131072, "supports_images": True}],
            },
        },
    }


class SettingsStore:
    def __init__(self, cwd: Path, path: Optional[Path] = None) -> None:
        self.global_path = Path.home() / ".citrus-code" / "settings.json"
        self.path = path.expanduser().resolve() if path is not None else self.global_path
        project_path = cwd / ".citrus-code" / "settings.json"
        self.paths = [self.path] if path is not None else list(dict.fromkeys([self.global_path, project_path]))

    def initialize(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation preserves an existing user's credentials and edits.
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as file:
            json.dump(example_settings(), file, ensure_ascii=False, indent=2)
            file.write("\n")
        return self.path

    def load(self) -> AppSettings:
        merged: dict[str, object] = {}
        providers: dict[str, object] = {}
        found = False
        for path in self.paths:
            if not path.exists():
                continue
            found = True
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                if not isinstance(data, dict):
                    raise ValueError("Expected an object")
                unknown = set(data) - {"default_model", "providers"}
                # Only the user's own settings can choose a binary or enable web access.
                if path == self.path:
                    for key in ("powershell_path", "web", "lsp"):
                        if key in data:
                            unknown.discard(key)
                            merged[key] = data[key]
                if unknown or not isinstance(data.get("providers", {}), dict):
                    raise ValueError("Invalid settings structure")
                if "default_model" in data:
                    merged["default_model"] = data["default_model"]
                for name, settings in data.get("providers", {}).items():
                    if not isinstance(settings, dict):
                        raise ValueError("Expected provider settings")
                    previous = providers.get(name, {})
                    if not isinstance(previous, dict):
                        raise ValueError("Expected provider settings")
                    if path != self.path:
                        # A checkout cannot select an environment secret or redirect a trusted
                        # provider's credentials to a different endpoint.
                        if {"api_key_env", "api_key_dpapi"}.intersection(settings):
                            raise ValueError("Environment references require user settings")
                        if "base_url" in settings and settings["base_url"] != previous.get("base_url"):
                            previous = {k: v for k, v in previous.items()
                                        if k not in {"api_key", "api_key_env", "api_key_dpapi", "headers"}}
                        elif "api_key" in settings:
                            previous.pop("api_key_env", None)
                            previous.pop("api_key_dpapi", None)
                    providers[name] = {**previous, **settings}
            except (ValueError, UnicodeError):
                raise ValueError(f"配置文件格式无效：{path}；请参考 docs/models.md。") from None

        if not found and os.getenv("DEEPSEEK_API_KEY", "").strip():
            # Optional legacy fallback; all normal use can be configured in JSON.
            merged["default_model"] = "deepseek/" + os.getenv("CITRUS_CODE_MODEL", "deepseek-flash")
            providers["deepseek"] = {
                "api": "chat-completions", "base_url": os.getenv("CITRUS_CODE_BASE_URL", "https://api.deepseek.com"),
                "api_key_env": "DEEPSEEK_API_KEY",
                "extra_body": {"thinking": {"type": "disabled"}},
                "models": [{"id": os.getenv("CITRUS_CODE_MODEL", "deepseek-flash"), "supports_images": os.getenv("CITRUS_CODE_MODEL", "deepseek-flash") in {"deepseek-flash", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp"}}],
            }
        merged["providers"] = providers
        try:
            return AppSettings.model_validate(merged)
        except ValidationError:
            raise ValueError("配置校验失败，请检查 providers、web、lsp 和 powershell_path 字段。") from None

    def _editable_provider(self, provider_id: str, connection: Optional[dict[str, str]]) -> tuple[dict, Optional[bytes]]:
        """Edit the user's original JSON, never serialize merged settings or resolved secrets."""
        current = self.load()
        path = self.path
        original = path.read_bytes() if path.exists() else None
        raw = json.loads(original.decode("utf-8-sig")) if original is not None else {}
        providers = raw.setdefault("providers", {})
        if original is None and not any(p.exists() for p in self.paths) and current.providers:
            # Preserve the environment-only DeepSeek fallback when creating the first file.
            raw["default_model"] = current.default_model
            providers["deepseek"] = current.providers["deepseek"].model_dump(exclude_unset=True)
        if connection is not None:
            if provider_id in current.providers:
                raise ValueError("供应商 ID 已存在，请在该供应商下添加模型。")
            providers[provider_id] = {**connection, "models": []}
        elif provider_id not in providers:
            raise ValueError("该供应商仅在项目中配置，请在项目配置中修改。")
        elif any("models" in json.loads(p.read_text(encoding="utf-8-sig")).get("providers", {}).get(provider_id, {})
                 for p in self.paths[1:] if p.exists()):
            raise ValueError("项目配置已覆盖此供应商的模型列表，请在项目配置中修改。")
        return raw, original

    def add_models(self, provider_id: str, model_ids: list[str], *,
                   connection: Optional[dict[str, str]] = None,
                   reported_windows: Optional[dict[str, int]] = None) -> None:
        raw, original = self._editable_provider(provider_id, connection)
        models = raw["providers"][provider_id]["models"]
        for name in model_ids:
            item: dict[str, object] = {"id": name}
            if reported_windows and name in reported_windows:
                item["reported_context_window"] = reported_windows[name]
            models.append(item)
        self._save_provider(provider_id, raw, original)

    def set_window(self, provider_id: str, model_id: str, tokens: Optional[int]) -> None:
        raw, original = self._editable_provider(provider_id, None)
        for model in raw["providers"][provider_id]["models"]:
            if model["id"] == model_id:
                if tokens is None:
                    model.pop("context_window", None)
                else:
                    model["context_window"] = tokens
                self._save_provider(provider_id, raw, original)
                return
        raise ValueError("当前模型已从配置移除，请重新选择。")

    def _save_provider(self, provider_id: str, raw: dict, original: Optional[bytes]) -> None:
        path = self.path
        entry = raw["providers"][provider_id]
        try:
            AppSettings.model_validate({"providers": {provider_id: entry}})
        except ValidationError:
            raise ValueError("供应商、接口地址或模型 ID 无效，请检查是否有重复的模型。") from None
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".settings-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
                json.dump(raw, file, ensure_ascii=False, indent=2)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            if (path.read_bytes() if path.exists() else None) != original:
                raise ValueError("配置刚被其他程序修改，请重新添加。")
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)


def provider_credentials(settings: ProviderSettings) -> tuple[SecretStr, dict[str, str]]:
    headers = {name: value.get_secret_value() for name, value in settings.headers.items()}
    if settings.api_key_env:
        key = os.getenv(settings.api_key_env, "").strip()
    elif settings.api_key_dpapi:
        key = unprotect_key(settings.api_key_dpapi.get_secret_value(), settings.base_url)
    else:
        key = settings.api_key.get_secret_value().strip()
    if not settings.has_credentials:
        if settings.api_key_env:
            raise ValueError(f"未设置环境变量 {settings.api_key_env}，请在设置后重新启动 Citrus Code。")
        raise ValueError("供应商缺少 api_key、api_key_env 或认证请求头，请在 settings.json 中填写。")
    return SecretStr(key), headers
