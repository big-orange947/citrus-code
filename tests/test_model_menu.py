import asyncio
import json
import os
import socket
import ssl
import tempfile
import unittest
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import httpx
from prompt_toolkit.application import create_app_session
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from citrus_code.ai.providers.transport import error_event
from citrus_code.ai.types import AssistantMessage, ModelContext, UserMessage
from citrus_code.cli.commands import SlashCommandCompleter
from citrus_code.cli.main import parse_options, run_application
from citrus_code.cli.models import ModelController
from citrus_code.cli.newapi import discover_models, normalize_base, parse_connection
from citrus_code.cli.render import Console
from citrus_code.cli.session_files import scan_sessions
from citrus_code.cli.terminal import InteractiveTerminal
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.settings import SettingsStore, provider_credentials


class ModelMenuTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "settings.json"
        self.path.write_text(json.dumps({
            "default_model": "direct/a",
            "web": {"tavily_api_key": "preserved"},
            "providers": {
                "direct": {"base_url": "https://direct.example", "api_key": "local",
                           "models": [{"id": "a"}, {"id": "relay/vendor/b"}]},
                "relay": {"name": "中转站", "base_url": "https://relay.example/v1", "api_key_env": "TEST_RELAY_KEY",
                          "models": [{"id": "a"}, {"id": "vendor/b", "name": "Beta", "supports_images": True}]},
            }
        }), encoding="utf-8")
        variables = patch.object(os, "environ", dict(os.environ, TEST_RELAY_KEY="env-secret",
                                                     TEST_MESSAGES_KEY="second-secret", TERM="xterm-256color"))
        variables.start()
        self.addCleanup(variables.stop)
        self.store = SettingsStore(self.root, self.path)
        self.requests = []

        def respond(request):
            self.requests.append(request)
            if request.method == "GET":
                return httpx.Response(200, json={"data": [{"id": "vendor/a"}, {"id": "vendor/a"},
                                                         {"id": "vendor/b", "context_length": 98304}, {"id": "\x1b[31m"}]})
            return httpx.Response(400, json={"error": {"message": "test only"}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        self.addAsyncCleanup(client.aclose)
        self.controller = ModelController(self.store, client, self.root, [], [], 4096)
        model = self.controller.resolve()
        self.manager = SessionManager.create(self.root, self.root / "test.jsonl")
        self.session = CodingSession(self.controller.provider(model), model, [], self.manager, auto_compact=False)
        self.console = Console()
        self.console.rich.file = StringIO()
        self.terminal = InteractiveTerminal(self.session, self.console, self.controller)

    async def test_reopen_prefers_workspace_selection_without_restoring_messages(self):
        await self.terminal._command("/model relay/vendor/b")
        self.assertEqual(scan_sessions(self.root, cwd=self.root.resolve())[1], ("relay", "vendor/b"))
        self.assertIsNone(scan_sessions(self.root, cwd=self.root / "other")[1])
        options = replace(parse_options(["--config", str(self.path), "--session-dir", str(self.root),
                                         "--cwd", str(self.root), "--tools", "read-only", "unused"]), prompt=None)
        selected = []

        async def inspect(terminal):
            model = terminal.session.model
            selected.append((model.provider, model.id))
            self.assertFalse(any(m.role == "user" for m in terminal.session.agent.state.messages))
            return 0

        client = httpx.AsyncClient
        transport = httpx.MockTransport(lambda req: self.fail("unexpected network call"))
        with patch.object(InteractiveTerminal, "run", inspect), patch("citrus_code.cli.main.MCPManager.refresh"), \
                patch("citrus_code.cli.main.httpx.AsyncClient", side_effect=lambda **kw: client(transport=transport, **kw)):
            self.assertEqual(await run_application(options), 0)
            self.assertEqual(await run_application(replace(options, provider="direct")), 0)
            self.assertEqual(await run_application(options), 0)
            del os.environ["TEST_RELAY_KEY"]
            self.assertEqual(await run_application(options), 0)
        self.assertEqual(selected, [("relay", "vendor/b"), ("direct", "a"), ("relay", "vendor/b"), ("direct", "a")])
        self.assertEqual(self.store.load().default_model, "direct/a")

    async def test_remember_same_id_across_providers_and_ignore_empty_launch(self):
        await self.terminal._command("/model relay/a")
        self.manager.append_message(UserMessage(content="hello", timestamp=1))
        empty = SessionManager.create(self.root, self.root / "empty.jsonl")
        empty.append_model_change("direct", "a")
        os.utime(self.manager.file_path, (1000000000, 1000000000))
        recent, saved = scan_sessions(self.root, cwd=self.root.resolve())
        self.assertEqual(saved, ("relay", "a"))
        self.assertEqual(len(recent), 1)

    def test_menu_groups_and_filters_models(self):
        menu = SlashCommandCompleter(models=lambda prefix: self.controller.choices(prefix, self.session.model))

        def choices(text):
            return list(menu.get_completions(Document("/model " + text), CompleteEvent()))

        self.assertEqual([item.text for item in choices("")], ["direct/", "relay/", "+", "+newapi"])
        self.assertEqual(choices("中转")[0].text, "relay/")
        self.assertEqual([item.text for item in choices("relay/")], ["relay/a", "relay/vendor/b", "+/relay"])
        self.assertEqual(choices("relay/beta")[0].text, "relay/vendor/b")
        self.assertIn("图片", choices("relay/vendor/")[0].display_meta_text)
        self.assertIn("当前", choices("direct/")[0].display_meta_text)
        self.assertNotIn("env-secret", str(choices("")))

    async def test_missing_env_does_not_switch_or_use_other_key(self):
        del os.environ["TEST_RELAY_KEY"]
        self.assertIn("缺少 TEST_RELAY_KEY", str(list(self.controller.choices("", self.session.model))))
        with self.assertRaisesRegex(ValueError, "TEST_RELAY_KEY"):
            await self.terminal._command("/model relay/a")
        self.assertEqual(self.session.model.provider, "direct")
        os.environ["TEST_RELAY_KEY"] = "new-key"
        await self.terminal._command("/model relay/vendor/b")
        self.assertEqual(self.session.model.id, "vendor/b")
        self.assertEqual(self.manager.build_context().provider, "relay")
        self.assertNotIn("new-key", self.manager.file_path.read_text(encoding="utf-8"))

    async def test_two_protocols_send_only_their_own_credentials(self):
        self.store.add_models("messages", ["vendor/c"], connection={
            "base_url": "https://messages.example", "api": "anthropic-messages", "api_key_env": "TEST_MESSAGES_KEY",
        })
        self.controller.reload()
        context = ModelContext(messages=[UserMessage(content="hello", timestamp=0)])
        for ref in ("relay/vendor/b", "messages/vendor/c"):
            model = self.controller.resolve(ref)
            async for _ in self.controller.provider(model).stream(model, context):
                pass
        first, second = self.requests
        self.assertEqual(str(first.url), "https://relay.example/v1/chat/completions")
        self.assertEqual(first.headers["authorization"], "Bearer env-secret")
        self.assertNotIn("x-api-key", first.headers)
        self.assertEqual(str(second.url), "https://messages.example/v1/messages")
        self.assertEqual(second.headers["x-api-key"], "second-secret")
        self.assertNotIn("authorization", second.headers)
        self.assertEqual(json.loads(second.content)["model"], "vendor/c")

    def test_add_models_preserves_config_and_rejects_duplicates(self):
        self.store.add_models("relay", ["vendor/c", "vendor/d"])
        original = self.path.read_bytes()
        self.assertNotIn(b"env-secret", original)
        self.assertEqual(json.loads(original)["web"]["tavily_api_key"], "preserved")
        self.assertEqual(self.store.load().resolve("relay/vendor/c").provider, "relay")
        with self.assertRaises(ValueError):
            self.store.add_models("relay", ["a"])
        self.assertEqual(original, self.path.read_bytes())

    def test_project_cannot_choose_env_or_redirect_inherited_key(self):
        project = self.root / ".citrus-code/settings.json"
        project.parent.mkdir()
        self.store.paths.append(project)
        project.write_text(json.dumps({"providers": {"relay": {"base_url": "https://other.example"}}}))
        with self.assertRaises(ValueError):
            provider_credentials(self.store.load().providers["relay"])
        project.write_text(json.dumps({"providers": {"relay": {"api_key_env": "TEST_MESSAGES_KEY"}}}))
        with self.assertRaises(ValueError):
            self.store.load()

    def test_creating_first_file_preserves_environment_only_configuration(self):
        self.path.unlink()
        with patch.object(os, "environ", {"DEEPSEEK_API_KEY": "old-secret"}):
            self.store.add_models("second", ["b"], connection={
                "base_url": "https://second.example", "api_key_env": "TEST_MESSAGES_KEY",
            })
            self.assertEqual(self.store.load().resolve().provider, "deepseek")
            self.assertNotIn(b"old-secret", self.path.read_bytes())

    async def drive(self, inputs):
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            runner = asyncio.create_task(self.terminal.run())
            try:
                await asyncio.sleep(0.25)
                for keys in inputs:
                    pipe.send_text(keys)
                    await asyncio.sleep(0.85 if keys == "\x1b" else 0.2)
            finally:
                pipe.send_text("\x03")
                self.assertEqual(await asyncio.wait_for(runner, 4), 0, self.console.rich.file.getvalue())

    async def test_keyboard_two_levels_and_back(self):
        down = "\x1b[B"
        await self.drive(["/model\r", down + "\r", "\x1b", down + "\r", down + "\r"])
        self.assertEqual(self.session.model.provider, "relay")
        self.assertEqual(self.session.model.id, "vendor/b")
        self.assertEqual(self.requests, [])

    async def test_wizard_creates_relay_then_selects_model(self):
        await self.drive(["/model\r", "\x1b[B\x1b[B\r", "extra\r", "2\r", "https://other.example\r",
                          "TEST_MESSAGES_KEY\r", "vendor/c,vendor/d\r", "y\r", "\r"])
        self.assertEqual(self.session.model.provider, "extra")
        self.assertEqual(self.session.model.id, "vendor/c")
        self.assertEqual(self.session.model.api, "anthropic-messages")
        self.assertNotIn("second-secret", self.path.read_text(encoding="utf-8"))
        self.assertEqual(self.requests, [])
        self.assertEqual(self.session.agent.state.messages, [])

    async def test_search_each_level_and_cancel_setup(self):
        before = self.path.read_bytes()
        await self.drive(["/model +\r", "discard\r", "\x1b", "/model\r", "rel", "\r", "beta", "\r"])
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.session.model.id, "vendor/b")
        self.assertEqual(self.session.agent.state.messages, [])

    async def test_add_to_existing_provider(self):
        await self.drive(["/model relay/\r", "\x1b[B\x1b[B\r", "vendor/c\r", "y\r", "vendor/c", "\r"])
        self.assertEqual(self.session.model.id, "vendor/c")
        self.assertEqual(self.session.model.provider, "relay")
        self.assertEqual(self.store.load().default_model, "direct/a")

    async def test_context_command_in_terminal(self):
        await self.drive(["/model context 200k\r"])
        self.assertEqual(self.session.model.context_window, 200000)
        self.assertEqual(self.store.load().resolve("direct/a").context_window, 200000)
        self.assertEqual(self.store.load().resolve("relay/a").context_window, 64000)
        self.assertEqual(self.session.agent.state.messages, [])
        self.assertEqual(self.requests, [])

    async def test_import_discovers_and_selects_without_sending_a_chat(self):
        connection = json.dumps({"_type": "newapi_channel_conn", "key": "env-secret",
                                 "url": "https://proxy.example"})
        env = [] if os.name == "nt" else ["TEST_RELAY_KEY\r"]
        await self.drive(["/model import\r", connection + "\r", *env, "y\r", "\x1b[B\r"])
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        self.assertEqual((request.method, str(request.url)), ("GET", "https://proxy.example/v1/models"))
        self.assertEqual(request.headers["authorization"], "Bearer env-secret")
        self.assertEqual(self.session.model.provider, "proxy-example")
        self.assertEqual(self.session.model.id, "vendor/b")
        self.assertEqual(self.session.model.context_window, 98304)
        self.assertEqual(self.session.model.window_source, "接口返回")
        provider = self.store.load().providers["proxy-example"]
        self.assertEqual([m.id for m in provider.models], ["vendor/a", "vendor/b"])
        self.assertEqual(provider_credentials(provider)[0].get_secret_value(), "env-secret")
        for value in (self.path.read_text(encoding="utf-8"), self.manager.file_path.read_text(encoding="utf-8"),
                      self.console.rich.file.getvalue()):
            self.assertNotIn("env-secret", value)
        self.assertEqual(self.session.agent.state.messages, [])

    async def test_import_cancellation_and_accidental_paste(self):
        before = self.path.read_bytes()
        connection = json.dumps({"_type": "newapi_channel_conn", "key": "env-secret",
                                 "url": "https://proxy.example/v1/"})
        env = [] if os.name == "nt" else ["TEST_RELAY_KEY\r"]
        await self.drive([connection + "\r", "/model import\r", connection + "\r", *env, "n\r"])
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.requests, [])
        self.assertEqual(self.session.agent.state.messages, [])

    async def test_import_refuses_terminal_without_password_masking(self):
        with patch("citrus_code.cli.model_setup.is_dumb_terminal", return_value=True):
            await self.drive(["/model import\r"])
        self.assertIn("无法隐藏输入", self.console.rich.file.getvalue())
        self.assertEqual(self.requests, [])

    async def test_window_sources_compaction_and_override_are_per_model(self):
        self.store.add_models("relay", ["claude-haiku-4-5", "gpt-4o", "cli/claude-opus-4-6", "gpt-5.2"],
                              reported_windows={"gpt-4o": 32000})
        self.controller.reload()
        self.assertEqual(self.controller.resolve("cli/claude-opus-4-6").context_window, 1_000_000)
        self.assertEqual(self.controller.resolve("gpt-5.2").context_window, 400000)
        self.assertEqual(self.controller.resolve("claude-haiku-4-5").context_window, 200000)
        self.assertEqual(self.controller.resolve("relay/a").context_window, 64000)
        self.controller.max_output_tokens = 131072
        model = self.controller.resolve("relay/gpt-4o")
        manager = SessionManager.create(self.root, self.root / "switch.jsonl")
        session = CodingSession(self.controller.provider(model), model, [], manager)
        console = Console()
        console.rich.file = StringIO()
        terminal = InteractiveTerminal(session, console, self.controller)
        await terminal._command("/model relay/gpt-4o")
        self.assertEqual(console.context_window, 32000)
        self.assertEqual(console.max_output_tokens, 12800)
        self.assertEqual(session.compaction._threshold, 19200)
        await terminal._command("/model context 128k")
        self.assertEqual(self.store.load().resolve("relay/gpt-4o").context_window, 128000)
        self.assertEqual(console.window_source, "配置")
        self.assertEqual(session.compaction._threshold, 76800)
        self.assertEqual(console.context_window, 128000)
        with self.assertRaises(ValueError):
            await terminal._command("/model context 0")
        await terminal._command("/model context auto")
        self.assertEqual(console.window_source, "接口返回")
        self.assertEqual(console.context_window, 32000)
        await terminal._command("/model relay/a")
        self.assertEqual(console.window_source, "默认预算")
        self.assertIn("上下文 -- / 64k", "".join(text for _, text in terminal._toolbar()))
        await terminal._command("/model relay/claude-haiku-4-5")
        self.assertEqual(console.window_source, "型号估算")
        self.assertIn("上下文 -- / 200k", "".join(text for _, text in terminal._toolbar()))
        self.assertEqual(self.requests, [])

    async def test_correct_api_address_before_contacting_relay(self):
        connection = json.dumps({"_type": "newapi_channel_conn", "key": "env-secret",
                                 "url": "https://obsolete.example"})
        env = [] if os.name == "nt" else ["TEST_RELAY_KEY\r"]
        await self.drive(["/model import\r", connection + "\r", *env,
                          "https://valid.example/prefix/v1/models\r", "y\r", "\r"])
        self.assertEqual([str(r.url) for r in self.requests], ["https://valid.example/prefix/v1/models"])
        self.assertEqual(self.session.model.base_url, "https://valid.example/prefix/v1")
        self.assertEqual(self.session.model.provider, "valid-example")
        self.assertEqual(normalize_base("https://valid.example/v1/chat/completions/"), "https://valid.example/v1")

    async def test_failed_discovery_can_change_host_but_must_reconfirm(self):
        def respond(request):
            self.requests.append(request)
            if request.url.host == "bad.example":
                raise httpx.ConnectError("secret details") from socket.gaierror(11001, "getaddrinfo failed")
            return httpx.Response(200, json={"data": [{"id": "good"}]})

        connection = json.dumps({"_type": "newapi_channel_conn", "key": "env-secret", "url": "https://bad.example"})
        env = [] if os.name == "nt" else ["TEST_RELAY_KEY\r"]
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            self.controller.client = client
            inputs = ["/model import\r", connection + "\r", *env, "y\r", "https://new.example\r"]
            original = self.path.read_bytes()
            await self.drive([*inputs, "n\r"])
            self.assertEqual([r.url.host for r in self.requests], ["bad.example"])
            self.assertEqual(original, self.path.read_bytes())
            await self.drive([*inputs, "y\r", "\r"])
        self.assertEqual(self.session.model.id, "good")
        self.assertEqual([r.url.host for r in self.requests], ["bad.example", "bad.example", "new.example"])
        provider = self.store.load().providers["new-example"]
        self.assertEqual(provider_credentials(provider)[0].get_secret_value(), "env-secret")
        self.assertNotIn("bad.example", self.path.read_text(encoding="utf-8"))

    async def test_connection_diagnostics_identify_failure_without_credentials(self):
        base, key = parse_connection('{"_type":"newapi_channel_conn","key":"env-secret","url":"https://relay.example"}')
        for problem, expected in [(socket.gaierror(), "DNS"), (ssl.SSLCertVerificationError(), "证书"),
                                  (ConnectionRefusedError(), "拒绝"), (ssl.SSLError(), "握手")]:
            def fail(request):
                raise httpx.ConnectError("env-secret") from problem
            async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
                with self.assertRaisesRegex(ValueError, expected) as caught:
                    await discover_models(client, base, key)
                self.assertNotIn("env-secret", str(caught.exception))
                self.assertIn("relay.example", str(caught.exception))
        message = AssistantMessage(content=[], api="chat-completions", provider="relay", model="a",
                                   usage=None, stop_reason="pending", timestamp=0)
        event = error_event(message, httpx.ProxyError("env-secret", request=httpx.Request("POST", base)))
        self.assertIn("代理", event.error.error_message)
        self.assertNotIn("env-secret", event.error.error_message)

    async def test_discovery_rejects_redirects_errors_and_invalid_lists(self):
        base, key = parse_connection(r'{"\_type":"newapi_channel_conn","key":"sample-secret","url":"https\://example.org/v1/"}')
        self.assertEqual(base, "https://example.org/v1")
        for status, payload in [(302, {}), (403, {"message": "sample-secret"}), (200, {}), (200, {"data": []})]:
            def handler(request):
                self.assertEqual(request.url.host, "example.org")
                return httpx.Response(status, json=payload, headers={"Location": "https://other.example"})
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True) as client:
                with self.assertRaises(ValueError) as error:
                    await discover_models(client, base, key)
                self.assertNotIn("sample-secret", str(error.exception))
        for url in ("http://remote.example", "https://name@site.example", "https://site.example?key=x"):
            with self.assertRaises(ValueError):
                parse_connection(json.dumps({"_type": "newapi_channel_conn", "url": url, "key": "test"}))
