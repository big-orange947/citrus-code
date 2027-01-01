import asyncio
import gzip
import json
from pathlib import Path
import ssl
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from pydantic import SecretStr

from citrus_code.agent.hooks import AgentHooks
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import ToolCall
from citrus_code.cli.main import parse_options, run_application
from citrus_code.cli.render import Console
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.tools import web_http
from citrus_code.coding.tools.web import WebFetch, WebSearch
from citrus_code.settings import SettingsStore, WebSettings


def response(text, media="text/html", status=200, **headers):
    body = text.encode() if isinstance(text, str) else text
    return httpx.Response(status, headers={"content-type": media, **headers}, stream=httpx.ByteStream(body))


class WebTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.responses = []
        self.hosts = {}
        self.routes = []
        self.tls = []
        self.timeouts = []
        self.proxies = {}

        def handler(req):
            self.calls.append(req)
            result = self.responses.pop(0)
            if isinstance(result, Exception):
                raise result
            return result

        async def resolve(host, port, **kwargs):
            return [(None, None, None, "", (ip, port)) for ip in self.hosts.get(host, ["93.184.216.34"])]

        client = httpx.AsyncClient

        def make_client(**kwargs):
            # A proxy mount would otherwise take precedence over MockTransport.
            self.routes.append(kwargs.pop("proxy", None))
            self.tls.append(kwargs.get("verify", True))
            self.timeouts.append(kwargs.get("timeout"))
            if "trust_env" in kwargs:
                self.assertFalse(kwargs["trust_env"])
                self.assertFalse(kwargs["follow_redirects"])
            return client(transport=httpx.MockTransport(handler), **kwargs)

        for mock in (patch.object(httpx, "AsyncClient", make_client),
                     patch.object(web_http, "getproxies", return_value=self.proxies),
                     patch.object(web_http, "proxy_bypass", return_value=False),
                     patch.object(asyncio.get_running_loop(), "getaddrinfo", resolve)):
            mock.start()
            self.addCleanup(mock.stop)
        self.search = WebSearch(SecretStr("test-key"))
        self.fetch = WebFetch()

    async def test_search_and_read(self):
        hit = {"url": "https://docs.example/python", "title": "Docs", "content": "a" * 600}
        self.responses = [
            response(json.dumps({"results": [{"url": "file:///private"}, hit, hit]}), "application/json"),
            response("<title>Docs &amp; More</title><nav>links</nav>menu<div role='main'><div>正文</div>"
                     "<script>bad</script><style>css</style><pre>x\n  y</pre></div>sidebar"),
            response("abcdef", "text/plain"),
        ]
        result = await self.search.execute("s", {"query": "Python 文档"})
        items = json.loads(result.content[0].text)["results"]
        self.assertEqual(len(items), 1)
        self.assertEqual(len(items[0]["snippet"]), 360)
        self.assertEqual(self.calls[0].headers["host"], "api.tavily.com")
        self.assertEqual(json.loads(self.calls[0].content)["query"], "Python 文档")
        result = await self.fetch.execute("f", {"url": items[0]["url"]})
        data = json.loads(result.content[0].text)
        self.assertTrue(data["untrusted_web_data"])
        self.assertEqual(data["title"], "Docs & More")
        self.assertEqual(data["text"], "正文\nx\n  y")
        self.assertIsNone(data["next_offset"])
        result = await self.fetch.execute("more", {"url": hit["url"], "offset": 1, "max_chars": 2})
        data = json.loads(result.content[0].text)
        self.assertEqual((data["text"], data["next_offset"]), ("bc", 3))

    async def test_tavily_key_bound_to_provider(self):
        with self.assertRaisesRegex(ValueError, "tavily_api_key"):
            await WebSearch(SecretStr(" ")).execute("s", {"query": "test"})
        self.assertFalse(self.calls)
        key = "private-value"
        search = WebSearch(SecretStr(key))
        self.responses = [response('{"results":[]}', "application/json"),
                          response("", status=302, location="https://other.example/"),
                          response("ok")]
        self.assertNotIn(key, search.get_definition().model_dump_json())
        result = await search.execute("s", {"query": "test", "limit": 2})
        self.assertNotIn(key, result.content[0].text)
        self.assertEqual(self.calls[0].headers["authorization"], "Bearer " + key)
        self.assertEqual(json.loads(self.calls[0].content)["max_results"], 2)
        with self.assertRaisesRegex(ValueError, "重定向"):
            await search.execute("s", {"query": "test"})
        await self.fetch.execute("f", {"url": "https://example.org/"})
        self.assertNotIn("authorization", self.calls[-1].headers)
        self.assertEqual(len(self.calls), 3)

    async def test_github_hosts_mapping_and_extract(self):
        self.hosts["github.com"] = ["127.0.0.1"]
        url = "https://github.com/xerj-org/xerj"
        with self.assertRaisesRegex(ValueError, "hosts"):
            await self.fetch.execute("f", {"url": url})
        self.assertFalse(self.calls)
        self.responses = [response('{"results":[{"raw_content":"# readme"}]}', "application/json"),
                          response('{"results":[],"failed_results":[{}]}', "application/json")]
        fetch = WebFetch(SecretStr("test-key"))
        result = await fetch.execute("f", {"url": url + "?secret=test#x"})
        self.assertEqual(json.loads(result.content[0].text)["text"], "# readme")
        self.assertEqual(self.calls[0].headers["host"], "api.tavily.com")
        self.assertEqual(self.calls[0].url.path, "/extract")
        self.assertEqual(json.loads(self.calls[0].content)["urls"], [url])
        with self.assertRaisesRegex(ValueError, "无法提取"):
            await fetch.execute("f", {"url": url})

    async def test_pinned_address_and_redirect(self):
        self.responses = [response("", status=302, location="/guide", **{"set-cookie": "x=private"}),
                          response(gzip.compress(b"<main>ok</main>"), **{"content-encoding": "gzip"})]
        result = await self.fetch.execute("f", {"url": "https://docs.example/start#here"})
        self.assertEqual(json.loads(result.content[0].text)["url"], "https://docs.example/guide")
        for req in self.calls:
            self.assertEqual(req.url.host, "93.184.216.34")
            self.assertEqual(req.headers["host"], "docs.example")
            self.assertEqual(req.extensions["sni_hostname"], "docs.example")
            self.assertNotIn("cookie", req.headers)

    async def test_system_proxy_preserves_github_host_and_validates_tls(self):
        proxy = "http://127.0.0.1:7897"
        self.proxies["https"] = proxy
        self.hosts["github.com"] = ["127.0.0.1"]
        self.hosts["raw.githubusercontent.com"] = ["198.18.0.12"]
        raw = "https://raw.githubusercontent.com/example/repo/main/README.md"
        self.responses = [response("", status=302, location=raw), response("readme", "text/plain")]
        with patch.object(web_http, "sys", platform="win32"):
            result = await self.fetch.execute("read", {"url": "https://github.com/example/repo"})
        self.assertEqual(json.loads(result.content[0].text)["text"], "readme")
        self.assertEqual(self.routes, [proxy, proxy])
        self.assertEqual([r.url.host for r in self.calls], ["github.com", "raw.githubusercontent.com"])
        for context in self.tls:
            self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(context.check_hostname)

    async def test_bypass_direct_manual_override_and_bad_proxy(self):
        url = "https://github.com/example/repo/blob/main/example.py"
        self.hosts["github.com"] = ["127.0.0.1"]
        self.proxies["https"] = "http://127.0.0.1:1234"
        with patch.object(web_http, "proxy_bypass", return_value=True):
            with self.assertRaisesRegex(ValueError, "公网"):
                await self.fetch.execute("f", {"url": url})
        with self.assertRaisesRegex(ValueError, "公网"):
            await WebFetch(proxy="direct").execute("f", {"url": url})
        self.responses = [response("manual")]
        await WebFetch(proxy="http://127.0.0.1:9999").execute("f", {"url": url})
        self.assertEqual(self.routes, ["http://127.0.0.1:9999"])
        for bad in ("ftp://host:80", "http://a:pass@host:80", "http://host:7890/path",
                    "not-a-proxy", "http://host:0", "https://host:99999"):
            with self.assertRaises(ValueError):
                WebSettings(proxy=bad)
        self.proxies["https"] = "socks5://user:private@localhost:9000"
        with self.assertRaisesRegex(ValueError, "HTTP") as error:
            await self.fetch.execute("read", {"url": url})
        self.assertNotIn("private", str(error.exception))

    async def test_proxy_cannot_bypass_untrusted_hosts_or_redirects(self):
        self.proxies["https"] = "http://127.0.0.1:7897"
        for host in ("github.com.evil.example", "github.com.", "internal.example", "127.0.0.1"):
            self.hosts[host] = ["127.0.0.1"]
            with self.assertRaisesRegex(ValueError, "公网"):
                await web_http.request("https://" + host + "/")
        self.hosts["github.com"] = ["127.0.0.1"]
        with self.assertRaisesRegex(ValueError, "公网"):
            await web_http.request("http://github.com/")
        self.responses = [response("", status=302, location="https://internal.example/")]
        with self.assertRaisesRegex(ValueError, "公网"):
            await self.fetch.execute("f", {"url": "https://github.com/example/repo"})
        self.assertEqual(len(self.calls), 1)

    async def test_tavily_extract_fallback_and_key_scope(self):
        self.proxies["https"] = "http://127.0.0.1:7897"
        self.hosts["api.tavily.com"] = ["198.18.0.4"]
        self.hosts["github.com"] = ["127.0.0.1"]
        source = "https://github.com/Ephemeral-AI-Lab/layerfs"
        self.responses = [response('{"results":[]}', "application/json"), response("<main>repository</main>")]
        result = await WebFetch(SecretStr("test-key")).execute("read", {"url": source + "?secret=test#top"})
        self.assertEqual(json.loads(result.content[0].text)["text"], "repository")
        self.assertEqual([str(r.url) for r in self.calls], [web_http.TAVILY_EXTRACT, source])
        self.assertEqual(self.calls[0].headers["authorization"], "Bearer test-key")
        self.assertNotIn("authorization", self.calls[1].headers)
        self.assertIs(self.tls[0], True)

    async def test_extract_does_not_mask_auth_or_policy_errors(self):
        self.proxies["https"] = "http://127.0.0.1:7897"
        self.responses = [response("", status=401), response("", status=429),
                          response("", status=302, location="https://github.com/"),
                          httpx.ConnectError("CERTIFICATE_VERIFY_FAILED")]
        fetch = WebFetch(SecretStr("test-key"))
        for message in ("认证", "限流", "重定向", "证书"):
            with self.assertRaisesRegex(ValueError, message):
                await fetch.execute("read", {"url": "https://github.com/example/repo"})
        self.assertEqual([str(r.url) for r in self.calls], [web_http.TAVILY_EXTRACT] * 4)

    async def test_proxy_search_retries_only_before_send(self):
        self.proxies["https"] = "http://127.0.0.1:7897"
        self.responses = [httpx.ConnectTimeout("test"), response('{"results":[]}', "application/json"),
                          httpx.ReadTimeout("test-key"), httpx.ProxyError("private"),
                          httpx.ConnectError("CERTIFICATE_VERIFY_FAILED")]
        with patch.object(web_http.asyncio, "sleep", AsyncMock()):
            await self.search.execute("id", {"query": "python"})
            self.assertEqual(len(self.calls), 2)
            self.assertEqual(self.routes, [self.proxies["https"]] * 2)
            self.assertEqual(self.calls[0].url.host, "api.tavily.com")
            self.assertGreaterEqual(self.timeouts[0].read, 30)
            for message in ("超时", "代理", "证书"):
                with self.assertRaisesRegex(ValueError, message) as error:
                    await self.search.execute("id", {"query": "python"})
                self.assertNotIn("test-key", str(error.exception))
                self.assertNotIn("private", str(error.exception))
        self.assertEqual(len(self.calls), 5)

    async def test_bad_targets_and_mixed_dns_fail_closed(self):
        for value in ("file:///a", "https://user:pass@host/", "http://host:8080", "ftp://host/", "data:,x"):
            with self.assertRaises(ValueError):
                await web_http.request(value)
        for ip in ("127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "fe80::1", "::ffff:127.0.0.1",
                   "224.0.0.1", "100.64.0.1", "64:ff9b::a00:1"):
            self.hosts["mixed.example"] = ["93.184.216.34", ip]
            with self.assertRaisesRegex(ValueError, "公网"):
                await web_http.request("https://mixed.example/")
        self.assertFalse(self.calls)
        self.responses = [response("", status=302, location="https://mixed.example/")]
        with self.assertRaisesRegex(ValueError, "公网"):
            await web_http.request("https://docs.example/")
        self.assertEqual(len(self.calls), 1)

    async def test_size_status_and_type_limits(self):
        self.responses = [
            response("x" * 101), response(gzip.compress(b"x" * 101), **{"content-encoding": "gzip"}),
            response("x", "application/pdf"), response("x", status=429),
            response("", status=301, location="http://example.org/"),
        ]
        with patch.object(web_http, "MAX_BYTES", 100):
            for error in ("2 MiB", "2 MiB", "文件类型", "429", "降级"):
                with self.assertRaisesRegex(ValueError, error):
                    await web_http.request("https://example.org/")

    async def test_policy_and_dispatch(self):
        class Policy(AgentHooks):
            async def before_tool(self, call):
                if call.name == "web_search":
                    return "disabled"
                return None

        with tempfile.TemporaryDirectory() as folder:
            provider = FakeProvider([])
            session = CodingSession(provider, provider.get_models()[0], [self.search, self.fetch],
                                    SessionManager(Path(folder)), hooks=Policy())
            runner = session.agent._runner
            names = {tool.name for tool in runner.get_definitions()}
            self.assertTrue({"tool_search", "tool_call"}.issubset(names))
            self.assertFalse({"web_search", "web_fetch"} & names)
            for query, name in (("联网搜索", "web_search"), ("读取网页", "web_fetch")):
                result = await runner.execute(ToolCall(id="s", name="tool_search", arguments={"query": query}))
                self.assertEqual(json.loads(result.message.content[0].text)["results"][0]["name"], name)
            denied = await runner.execute(ToolCall(id="d", name="tool_call", arguments={
                "name": "web_search", "arguments": {"query": "test"}}))
            self.assertTrue(denied.details["blocked"])
            call = ToolCall(id="f", name="tool_call", arguments={
                "name": "web_fetch", "arguments": {"url": "https://docs.example/?token=private"}})
            self.assertNotIn("private", Console()._call_summary(call))
            self.assertFalse(self.calls)
            self.responses = [response("<main>hello</main>")]
            result = await runner.execute(call)
            self.assertEqual(json.loads(result.message.content[0].text)["text"], "hello")
            self.assertEqual(result.message.tool_call_id, "f")
            await session.subagents.close()

    async def test_settings_scope_and_read_only(self):
        requests = []

        async def stream(provider, model, context, options=None):
            requests.append(next((tool.description for tool in context.tools if tool.name == "tool_search"), ""))
            async for event in original(provider, model, context, options):
                yield event

        original = FakeProvider.stream
        with tempfile.TemporaryDirectory() as folder, patch.object(Path, "home", return_value=Path(folder) / "user"):
            root = Path(folder)
            config = root / ".citrus-code/settings.json"
            config.parent.mkdir()
            config.write_text('{"web":{"enabled":false}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                SettingsStore(root).load()
            self.assertFalse(SettingsStore(root, config).load().web.enabled)
            config.unlink()
            store = SettingsStore(root)
            store.path.parent.mkdir(parents=True)
            with patch.object(FakeProvider, "stream", stream):
                for mode, enabled, key in (("coding", True, ""), ("read-only", True, "dummy"),
                                           ("coding", False, "dummy"), ("coding", True, "dummy")):
                    web = {"enabled": enabled, "tavily_api_key": key}
                    store.path.write_text(json.dumps({"web": web, "lsp": {"enabled": False}}),
                                          encoding="utf-8")
                    options = parse_options(["--fake", "--cwd", folder, "--tools", mode, "test"])
                    self.assertEqual(await run_application(options), 0)
            self.assertEqual(["web_fetch" in text for text in requests], [True, False, False, True])
            self.assertEqual(["web_search" in text for text in requests], [False, False, False, True])
            self.assertNotIn("dummy", str(requests))
            self.assertFalse(self.calls)
