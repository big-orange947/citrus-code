"""Import a New API connection, with explicit confirmation before discovery."""

import json
import re

import httpx
from pydantic import SecretStr

from ..ai.providers.transport import connection_detail
from ..ai.model_limits import parse_window


def normalize_base(url: str) -> str:
    url = url.strip().rstrip("/")
    try:
        target = httpx.URL(url)
    except (httpx.InvalidURL, ValueError):
        raise ValueError("API 地址格式无效。") from None
    if (not target.host or target.userinfo or not url.isprintable()
            or any(c in url for c in "\\?#") or any(c.isspace() for c in url)):
        raise ValueError("请输入不含账号、密钥和查询参数的 API 地址。")
    if target.scheme != "https" and not (
        target.scheme == "http" and target.host in ("localhost", "127.0.0.1", "::1")
    ):
        raise ValueError("中转站的远程地址需使用 HTTPS。")
    base = str(target).rstrip("/")
    for suffix in ("/v1/models", "/v1/chat/completions"):
        if base.endswith(suffix):
            return base[:-len(suffix)] + "/v1"
    return base if base.endswith("/v1") else base + "/v1"


def parse_connection(text: str) -> tuple[str, SecretStr]:
    try:
        data = json.loads(text.replace(r"\_", "_").replace(r"\:", ":"))
        if not isinstance(data, dict) or data.get("_type") != "newapi_channel_conn":
            raise ValueError
        url, key = data["url"], data["key"]
        if not isinstance(url, str) or not isinstance(key, str):
            raise ValueError
        key = key.strip()
        if not re.fullmatch(r"[!-~]+", key) or len(key) > 8192:
            raise ValueError
    except (ValueError, KeyError, RecursionError):
        raise ValueError("连接信息无效，请粘贴完整的 New API 连接 JSON。") from None
    return normalize_base(url), SecretStr(key)


async def discover_models(client: httpx.AsyncClient, base: str, key: SecretStr) -> tuple[list[str], dict[str, int]]:
    try:
        async with client.stream("GET", base + "/models", follow_redirects=False, timeout=12,
                                 headers={"Authorization": "Bearer " + key.get_secret_value(),
                                          "Accept": "application/json"}) as response:
            if response.status_code in (401, 403):
                raise ValueError("中转站拒绝访问，请检查密钥和模型权限。")
            if not response.is_success:
                raise ValueError(f"获取模型列表失败，HTTP {response.status_code}，请检查接口地址。")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > 4 * 1024 * 1024:
                    raise ValueError("模型列表响应过大。")
                body.extend(chunk)
    except httpx.HTTPError as exc:
        raise ValueError(connection_detail(base, exc)) from None
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        raise ValueError("中转站未返回有效 JSON，请检查接口地址。") from None
    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise ValueError("中转站未返回兼容 /v1/models 的模型列表。")
    ids = []
    seen = set()
    windows: dict[str, int] = {}
    for item in items:
        name = item.get("id") if isinstance(item, dict) else None
        if (isinstance(name, str) and 0 < len(name) <= 256 and name.isprintable()
                and not any(c.isspace() for c in name) and name not in seen
                and key.get_secret_value() not in name):
            ids.append(name)
            seen.add(name)
            for field in ("context_window", "context_length", "max_context_length", "contextWindow", "max_model_len"):
                if field in item:
                    try:
                        windows[name] = parse_window(str(item[field]))
                        break
                    except ValueError:
                        continue
    if not ids:
        raise ValueError("该密钥没有可用模型，请检查中转站的分组和权限。")
    return ids, windows
