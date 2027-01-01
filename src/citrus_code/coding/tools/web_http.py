"""Bounded public HTTP requests for built-in web tools."""
import asyncio
from dataclasses import dataclass
from ipaddress import ip_address, ip_network
import socket
import ssl
import sys
from typing import Optional
from urllib.request import getproxies, proxy_bypass
import zlib

import httpx

MAX_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 4
TAVILY = "https://api.tavily.com/search"
TAVILY_EXTRACT = "https://api.tavily.com/extract"
GITHUB_HOSTS = frozenset({
    "github.com", "www.github.com", "api.github.com", "docs.github.com", "gist.github.com",
    "raw.githubusercontent.com", "gist.githubusercontent.com", "objects.githubusercontent.com",
    "codeload.github.com",
})
REQUEST_TIMEOUT = 45
# Reject translation/tunnel ranges as well as non-public destinations. Some
# older supported Python releases classify these as globally reachable.
_SPECIAL = tuple(ip_network(block) for block in (
    "192.0.0.0/24", "64:ff9b::/96", "64:ff9b:1::/48", "2001::/23", "2002::/16", "3fff::/20",
))


class WebUnavailable(ValueError):
    """A temporary failure for which an alternate public source is appropriate."""


@dataclass(frozen=True)
class Document:
    url: str
    media: str
    text: str


def proxy_for(url: httpx.URL, mode: str) -> Optional[str]:
    # Only these exact TLS origins may use CONNECT with remote DNS. In
    # particular, never delegate arbitrary model-supplied hosts to a proxy.
    host = url.raw_host.decode("ascii")
    if (mode == "direct" or url.scheme != "https" or
            (host not in GITHUB_HOSTS and str(url) not in (TAVILY, TAVILY_EXTRACT))):
        return None
    if mode == "auto":
        proxies = getproxies()
        mode = proxies.get("https") or proxies.get("all") or ""
        if not mode or proxy_bypass(host):
            return None
        if "://" not in mode:
            mode = "http://" + mode
    try:
        proxy = httpx.URL(mode)
    except (httpx.InvalidURL, UnicodeError, ValueError):
        raise ValueError("代理地址无效，请检查系统代理或 web.proxy。") from None
    if proxy.scheme not in ("http", "https") or not proxy.host or proxy.raw_path != b"/" or proxy.fragment:
        raise ValueError("请使用 HTTP(S) 代理或混合端口，检查系统代理或 web.proxy。")
    return str(proxy)


def _github_tls() -> ssl.SSLContext:
    # Windows accelerators may present a certificate issued by a local CA.
    # Keep hostname and chain verification enabled. Never use this for API keys.
    context = httpx.create_ssl_context(trust_env=False)
    context.load_default_certs()
    return context


def public_url(value: str) -> httpx.URL:
    if len(value) > 4096 or "\\" in value or any(ord(c) < 32 for c in value):
        raise ValueError("网址格式无效或过长。")
    try:
        url = httpx.URL(value)
    except (httpx.InvalidURL, UnicodeError):
        raise ValueError("网址格式无效。") from None
    if (url.scheme not in ("http", "https") or not url.raw_host or url.userinfo
            or url.port is not None or b"%" in url.raw_host):
        raise ValueError("只支持不含凭据、使用标准端口的 HTTP/HTTPS 网址。")
    return url.copy_with(fragment=None)


async def _resolve(host: str, port: int) -> str:
    records = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not records:
        raise ValueError("域名没有可用地址。")
    addresses = [ip_address(record[4][0]) for record in records]
    for addr in addresses:
        if (not addr.is_global or addr.is_multicast or addr.is_reserved or addr.is_loopback
                or addr.is_link_local or getattr(addr, "ipv4_mapped", None)
                or any(addr in block for block in _SPECIAL)):
            hint = "若使用加速器，请开启系统代理或设置 web.proxy。" if host in GITHUB_HOSTS else ""
            raise ValueError(f"{host} 解析到本地或保留地址，仅允许访问公网地址。请检查 hosts 或 DNS。" + hint)
    # Many dual-stack hosts are reached from IPv4-only networks.
    return str(min(addresses, key=lambda addr: addr.version))


async def _body(response: httpx.Response) -> bytes:
    encoding = response.headers.get("content-encoding", "identity").lower()
    if encoding not in ("identity", "gzip"):
        raise ValueError("不支持此网页压缩格式。")
    inflater = zlib.decompressobj(16 + zlib.MAX_WBITS) if encoding == "gzip" else None
    data = bytearray()
    received = 0
    async for chunk in response.aiter_raw():
        received += len(chunk)
        if received > MAX_BYTES:
            raise ValueError("响应超过 2 MiB，请选择更小的页面。")
        data.extend(inflater.decompress(chunk, MAX_BYTES + 1 - len(data)) if inflater else chunk)
        if len(data) > MAX_BYTES:
            raise ValueError("解压后的响应超过 2 MiB。")
    if inflater and (not inflater.eof or inflater.unused_data):
        raise ValueError("网页压缩数据不完整或格式不支持。")
    return bytes(data)


async def _request(url: httpx.URL, key: str, payload: Optional[dict], proxy: str) -> Document:
    # Each hop uses its own connection and cookie jar. Never reuse a pooled
    # connection across different hostnames that happen to share an IP.
    for _ in range(MAX_REDIRECTS + 1):
        host = url.raw_host.decode("ascii")
        headers = {"User-Agent": "CitrusCode", "Accept-Encoding": "gzip, identity",
                   "Host": url.netloc.decode("ascii")}
        if key:
            if str(url) not in (TAVILY, TAVILY_EXTRACT) or payload is None:
                raise ValueError("搜索凭据只能用于指定服务。")
            headers["Authorization"] = "Bearer " + key
        route = await asyncio.to_thread(proxy_for, url, proxy)
        if route:
            target = url
        else:
            address = await _resolve(host, 443 if url.scheme == "https" else 80)
            target = url.copy_with(host=address)
        verify = await asyncio.to_thread(_github_tls) if route and host in GITHUB_HOSTS and sys.platform == "win32" else True
        timeout = httpx.Timeout(30, connect=10, write=10, pool=10)
        async with httpx.AsyncClient(trust_env=False, timeout=timeout, follow_redirects=False,
                                     proxy=route, verify=verify) as client:
            async with client.stream(
                "POST" if payload is not None else "GET", target,
                headers=headers, extensions={"sni_hostname": host}, json=payload,
            ) as response:
                if response.is_redirect:
                    if payload is not None or "location" not in response.headers:
                        raise ValueError("拒绝搜索服务重定向或无目标的跳转。")
                    target = public_url(str(url.join(response.headers["location"])))
                    if url.scheme == "https" and target.scheme != "https":
                        raise ValueError("拒绝从 HTTPS 降级到 HTTP。")
                    url = target
                    continue
                if response.status_code == 429:
                    raise ValueError("服务限流 (HTTP 429)，请稍后再试，不要反复请求。")
                if key and response.status_code in (401, 403):
                    raise ValueError("Tavily 认证失败，请检查 web.tavily_api_key。")
                if response.is_server_error:
                    raise WebUnavailable(f"服务暂时不可用 (HTTP {response.status_code})。")
                if not response.is_success:
                    raise ValueError(f"请求失败 (HTTP {response.status_code})。")
                media = response.headers.get("content-type", "").split(";")[0].strip().lower()
                if not (media.startswith("text/") or media in {"application/json", "application/xhtml+xml"}
                        or media.endswith("+json")):
                    raise ValueError("仅支持 HTML、文本和 JSON，无法读取此文件类型。")
                data = await _body(response)
                charset = response.charset_encoding or "utf-8-sig"
                try:
                    text = data.decode(charset, "replace")
                except (LookupError, UnicodeError):
                    text = data.decode("utf-8", "replace")
                return Document(str(url), media, text)
    raise ValueError("网页重定向次数过多。")


async def _connect(url: httpx.URL, key: str, payload: Optional[dict], proxy: str) -> Document:
    # Only retry failures before the request was sent. A timed-out Tavily
    # response may already have consumed credits.
    for delay in (0, 0.4):
        if delay:
            await asyncio.sleep(delay)
        try:
            return await _request(url, key, payload, proxy)
        except (httpx.ConnectTimeout, httpx.ConnectError) as exc:
            if "CERTIFICATE_VERIFY_FAILED" in str(exc):
                raise ValueError("HTTPS 证书验证失败，请检查代理或加速器的证书信任设置。") from None
    raise WebUnavailable("连接失败，请检查网络、系统代理和 web.proxy 端口。")


async def request(value: str, *, key: str = "", payload: Optional[dict] = None, proxy: str = "auto") -> Document:
    try:
        return await asyncio.wait_for(_connect(public_url(value), key, payload, proxy), REQUEST_TIMEOUT)
    except httpx.ProxyError:
        raise ValueError("代理连接失败，请检查系统代理、加速器或 web.proxy 配置。") from None
    except (asyncio.TimeoutError, httpx.TimeoutException):
        raise WebUnavailable("网络请求超时，请检查代理线路或稍后再试。") from None
    except (httpx.HTTPError, httpx.InvalidURL, OSError, UnicodeError, zlib.error):
        # Network errors may contain URLs, query strings or headers.
        raise ValueError("网络请求失败，请检查域名、连接或证书。") from None
