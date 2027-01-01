import json
from io import StringIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import httpx
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document

from citrus_code.ai.events import DoneEvent, ReasoningDeltaEvent, RetryEvent, StartEvent, TextStartEvent
from citrus_code.agent.events import ModelEvent
from citrus_code.ai.types import AssistantMessage, ModelContext, ToolDefinition, UserMessage
from citrus_code.cli.commands import SlashCommandCompleter
from citrus_code.cli.models import ModelController
from citrus_code.cli.render import Console
from citrus_code.cli.terminal import InteractiveTerminal
from citrus_code.settings import SettingsStore


class EffortTest(unittest.IsolatedAsyncioTestCase):
    async def test_request_changes_and_reasoning_history(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            settings_path = root / "settings.json"
            settings_path.write_text(json.dumps({"providers": {"deepseek": {
                "base_url": "https://api.deepseek.com", "auth": "none",
                "extra_body": {"thinking": {"type": "disabled"}},
                "models": [{"id": "deepseek-flash"}],
            }}}), encoding="utf-8")
            requests = []

            def handle(request):
                requests.append(json.loads(request.content))
                chunks = [
                    {"choices": [{"index": 0, "delta": {"reasoning_content": "reason"}, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {"content": "done"}, "finish_reason": "stop"}]},
                ]
                return httpx.Response(200, text="".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n",
                                      headers={"content-type": "text/event-stream"})

            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                controller = ModelController(SettingsStore(root, settings_path), client, root, [], [], 100)
                model = controller.resolve()
                provider = controller.provider(model)
                history = AssistantMessage(content=[], api=model.api, provider=model.provider, model=model.id,
                                           usage=None, stop_reason="stop", timestamp=0)
                context = ModelContext(messages=[UserMessage(content="hello", timestamp=0), history],
                                       tools=[ToolDefinition(name="test", description="test", parameters={"type": "object"})])
                for level in ("max", "low", "high"):
                    controller.set_effort(model, level)
                    events = [event async for event in provider.stream(model, context)]
                    done = next(event for event in events if isinstance(event, DoneEvent))
                    self.assertTrue(any(isinstance(event, ReasoningDeltaEvent) and event.delta == "reason" for event in events))
                    self.assertEqual(done.message.reasoning_content, "reason")
                    self.assertEqual(requests[-1]["thinking"], {"type": "enabled"})
                    self.assertEqual(requests[-1]["reasoning_effort"], level)
                    self.assertEqual(requests[-1]["messages"][-1]["reasoning_content"], "")
                history.reasoning_content = "previous reason"
                events = [event async for event in provider.stream(model, context)]
                self.assertTrue(any(isinstance(event, DoneEvent) for event in events))
                self.assertEqual(requests[-1]["messages"][-1]["reasoning_content"], "previous reason")
                self.assertEqual(controller.effort_for(model.model_copy(update={"base_url": "https://relay.example"})), "high")

    async def test_relay_aliases_share_menu_but_not_parameters_with_other_models(self):
        ids = ["DeepSeek-V4.1-Flash-1214", "deepseek-v4-pro-0813", "deepseek-v4-flash-0731",
               "deepSeek-v4.1-Flash-1017", "deepseek-v4.1-flash", "deepseek-v4.1-flash-1017",
               "vendor/DeepSeek-V4.1-Flash-1214"]
        payloads = []

        def handle(request):
            payloads.append(json.loads(request.content))
            return httpx.Response(400, json={"error": "test"})

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "settings.json"
            path.write_text(json.dumps({"providers": {"relay": {
                "base_url": "https://relay.example/v1", "auth": "none",
                "models": [{"id": name} for name in ids + ["another-model"]] + [
                    {"id": "deepseek-v4.1-pro", "max_output_tokens": 32768},
                ],
            }}}), encoding="utf-8")
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                controller = ModelController(SettingsStore(root, path), client, root, [], [], 131072)
                model = controller.resolve()
                console = Console()
                console.set_model(model, controller.options(model).max_output_tokens)
                session = SimpleNamespace(model=model, compaction=None, has_queued_messages=lambda: False)
                terminal = InteractiveTerminal(session, console, models=controller)
                await terminal._command("/effort")
                self.assertTrue(terminal._show_effort_menu)
                self.assertIn(("class:effort.max", "effort · max"), terminal._toolbar())
                provider = controller.provider(model)
                context = ModelContext(messages=[UserMessage(content="hello", timestamp=0)])
                for name in ids:
                    alias = controller.resolve("relay/" + name)
                    self.assertEqual(alias.context_window, 1_000_000)
                    for effort in ("low", "high", "max"):
                        controller.set_effort(alias, effort)
                        async for _ in provider.stream(alias, context, controller.options(alias)):
                            pass
                        self.assertEqual(payloads[-1]["model"], name)
                        self.assertEqual(payloads[-1]["max_tokens"], 131072)
                        self.assertEqual(payloads[-1]["thinking"], {"type": "enabled"})
                        self.assertEqual(payloads[-1]["reasoning_effort"], effort)
                other = controller.resolve("another-model")
                self.assertEqual(other.max_output_tokens, 32768)
                self.assertEqual(controller.options(controller.resolve("deepseek-v4.1-pro")).max_output_tokens, 32768)
                self.assertEqual(controller.options(model.model_copy(update={"context_window": 128000})).max_output_tokens, 51200)
                controller.max_output_tokens = 16384
                self.assertEqual(controller.options(model).max_output_tokens, 16384)
                async for _ in provider.stream(other, context):
                    pass
                self.assertNotIn("thinking", payloads[-1])
                self.assertNotIn("reasoning_effort", payloads[-1])
                self.assertIsNone(controller.effort_for(model.model_copy(update={"api": "anthropic-messages"})))

    async def test_thinking_preview_is_transient_and_cleared_on_retry(self):
        console = Console()
        console.rich.file = StringIO()
        console.begin_turn(None)
        message = AssistantMessage(content=[], api="chat-completions", provider="deepseek", model="deepseek-flash",
                                   usage=None, stop_reason="pending", timestamp=0)
        console.event(ModelEvent(event=ReasoningDeltaEvent(delta="checking", partial=message)))
        self.assertEqual(console.thinking, "checking")
        console.event(ModelEvent(event=TextStartEvent(content_index=0, partial=message)))
        self.assertEqual(console.thinking, "")
        console.event(ModelEvent(event=ReasoningDeltaEvent(delta="retry me", partial=message)))
        console.event(ModelEvent(event=RetryEvent(attempt=1, max_retries=3, delay_seconds=2, error_message="temporary")))
        self.assertEqual(console.thinking, "")
        self.assertIn("网络重试 1/3", console.activity)
        self.assertIn("2s 后重试", console.activity)
        console.event(ModelEvent(event=StartEvent(partial=message)))
        self.assertIn("网络重试 1/3", console.activity)
        console.event(ModelEvent(event=ReasoningDeltaEvent(delta="resumed", partial=message)))
        self.assertIn("思考中", console.activity)
        self.assertNotIn("重试", console.activity)
        console.event(ModelEvent(event=RetryEvent(attempt=2, max_retries=3, delay_seconds=0, error_message="temporary")))
        self.assertIn("正在连接", console.activity)
        console.end_turn()
        console.begin_turn(None)
        self.assertNotIn("重试", console.activity)
        self.assertEqual(console.rich.file.getvalue(), "")

    async def test_command_menu_and_colored_status(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "settings.json"
            path.write_text(json.dumps({"providers": {"deepseek": {"base_url": "https://api.deepseek.com",
                         "auth": "none", "models": [{"id": "deepseek-flash"}]}}}), encoding="utf-8")
            async with httpx.AsyncClient() as client:
                controller = ModelController(SettingsStore(root, path), client, root, [], [], 100)
                model = controller.resolve()
                console = Console()
                console.set_model(model, 100)
                session = SimpleNamespace(model=model, compaction=None, has_queued_messages=lambda: False)
                terminal = InteractiveTerminal(session, console, models=controller)
                self.assertEqual(controller.effort, "max")
                self.assertIn(("class:effort.max", "effort · max"), terminal._toolbar())
                await terminal._command("/effort")
                self.assertTrue(terminal._show_effort_menu)
                completions = SlashCommandCompleter().get_completions(Document("/effort "), CompleteEvent())
                self.assertEqual([item.text for item in completions], ["low", "high", "max"])
                await terminal._command("/effort low")
                self.assertIn(("class:effort.low", "effort · low"), terminal._toolbar())
                with self.assertRaises(ValueError):
                    await terminal._command("/effort invalid")
                terminal._active = object()
                with self.assertRaises(ValueError):
                    await terminal._command("/effort high")
                self.assertEqual(controller.effort, "low")


if __name__ == "__main__":
    unittest.main()
