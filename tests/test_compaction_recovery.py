import asyncio
import json
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx
from pydantic import SecretStr

from citrus_code.agent.cancellation import AbortSignal, AgentAbortedError
from citrus_code.ai.events import DoneEvent, ErrorEvent
from citrus_code.ai.providers.openai_compatible import OpenAICompatibleProvider
from citrus_code.ai.types import AssistantMessage, ModelOptions, ModelSpec, TextContent, Usage, UserMessage
from citrus_code.cli.render import Console
from citrus_code.cli.terminal import run_turn
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.compaction.summarize import SUMMARY_SYSTEM_PROMPT, generate_summary
from citrus_code.coding.session import CompactionEntry, SessionManager


MODEL = ModelSpec(id="DeepSeek-V4.1-Flash-1214", provider="relay", name="Flash", api="chat-completions",
                  base_url="https://example.invalid/v1", context_window=1_000_000, max_output_tokens=131072)


def response(text, reason="stop", tokens=600_010):
    return AssistantMessage(content=[TextContent(text=text)], model=MODEL.id, api=MODEL.api,
                            provider=MODEL.provider, timestamp=0, stop_reason=reason,
                            usage=Usage(input_tokens=tokens-1, output_tokens=1, total_tokens=tokens))


class Script:
    id = MODEL.provider

    def __init__(self, reasons):
        self.reasons = iter(reasons)
        self.batches = []
        self.normal = []
        self.release = asyncio.Event()

    async def stream(self, model, context, options=None):
        if context.messages[0].content != SUMMARY_SYSTEM_PROMPT:
            self.normal.append(context)
            self.release.set()
            yield DoneEvent(reason="stop", message=response("done"))
            return
        self.batches.append(context.messages[-1].content)
        reason = next(self.reasons)
        if reason == "error":
            yield ErrorEvent(reason="error", error=response("denied", "error"))
        else:
            text = "partial" if reason == "length" else f"summary-{len(self.batches)}"
            yield DoneEvent(reason=reason, message=response(text, reason))


class RecoveryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "session.jsonl"
        self.cache = self.path.with_suffix(".compaction.json")
        self.console = Console()
        self.console.rich.file = StringIO()

    def session(self, provider, tokens=600_010):
        manager = SessionManager.create(self.path.parent, self.path)
        manager.append_message(UserMessage(content="original task", timestamp=0), task_start=True)
        for i in range(7):
            manager.append_message(response(f"evidence {i}", tokens=tokens))
        manager.append_runtime("task_end", reason="error")
        return CodingSession(provider, MODEL, [], SessionManager.load(self.path),
                             options=ModelOptions(max_output_tokens=131072))

    async def test_only_summary_disables_deepseek_thinking(self):
        requests = []

        def handle(request):
            requests.append(json.loads(request.content))
            chunk = {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}
            return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            provider = OpenAICompatibleProvider(client, [MODEL], SecretStr(""), provider_id=MODEL.provider,
                reasoning_effort=lambda _: "max", extra_body={"reasoning_effort": "high", "thinking": {"type": "enabled"}})
            session = self.session(provider)
            self.assertEqual((await run_turn(session, self.console, "继续")).exit_code, 0)
        summary, task = requests
        self.assertEqual(summary["thinking"], {"type": "disabled"})
        self.assertNotIn("reasoning_effort", summary)
        self.assertEqual(summary["max_tokens"], 16384)
        self.assertEqual(task["thinking"], {"type": "enabled"})
        self.assertEqual(task["reasoning_effort"], "max")
        self.assertEqual(task["max_tokens"], 131072)
        self.assertEqual(task["messages"][-1]["content"], "继续")

    async def test_truncated_batch_split_then_commit_and_reload(self):
        provider = Script(["length", "stop", "stop"])
        session = self.session(provider)
        frames = []
        self.console.set_preview_listener(lambda: frames.append(self.console.activity))
        self.assertEqual((await run_turn(session, self.console, "继续")).exit_code, 0)
        self.assertTrue(any("拆分重试" in frame and "2/2" in frame for frame in frames))
        self.assertIn("上下文已压缩", self.console.rich.file.getvalue())
        self.assertNotIn("partial", "".join(provider.batches))
        self.assertIn("summary-2", provider.batches[-1])
        reloaded = SessionManager.load(self.path)
        self.assertEqual(reloaded.build_context().messages, session.agent.state.messages)
        self.assertEqual([e.summary for e in reloaded.get_branch() if isinstance(e, CompactionEntry)], ["summary-3"])
        self.assertFalse(self.cache.exists())

    async def test_failed_split_keeps_command_alive_and_defers_next_attempt(self):
        provider = Script(["length", "length"])
        session = self.session(provider)
        job = asyncio.create_task(provider.release.wait())
        shell = SimpleNamespace(name="powershell", output_path=None, last_result=None)
        session.subagents.shells.start(shell, job, None)
        result = await asyncio.wait_for(run_turn(session, self.console, "继续"), timeout=5)
        self.assertEqual(result.exit_code, 0)
        self.assertTrue(job.result())
        self.assertIn("暂用原上下文", self.console.rich.file.getvalue())
        self.assertEqual(len(provider.batches), 2)
        self.assertIn("original task", provider.normal[0].model_dump_json())
        self.assertIn("completed", provider.normal[-1].model_dump_json())
        self.assertFalse(any(isinstance(e, CompactionEntry) for e in session.session_manager.get_branch()))

    async def test_insufficient_headroom_stops_before_sending_original(self):
        provider = Script(["length", "length"])
        session = self.session(provider, tokens=900000)
        self.assertEqual((await run_turn(session, self.console, "继续")).exit_code, 1)
        self.assertFalse(provider.normal)
        self.assertIn("剩余窗口不足", self.console.rich.file.getvalue())

    async def test_permanent_failure_never_retries_as_task(self):
        provider = Script(["error"])
        self.assertEqual((await run_turn(self.session(provider), self.console, "继续")).exit_code, 1)
        self.assertFalse(provider.normal)

    async def test_reuse_only_completed_prefix_after_restart(self):
        messages = [UserMessage(content="A" * 410000, timestamp=0)]
        first = Script(["stop", "error"])
        with self.assertRaisesRegex(RuntimeError, "Summary request failed"):
            await generate_summary(first, MODEL, messages, AbortSignal(), checkpoint=self.cache)
        self.assertTrue(self.cache.exists())
        messages.append(UserMessage(content="later", timestamp=1))
        resumed = Script(["stop"])
        await generate_summary(resumed, MODEL, messages, AbortSignal(), checkpoint=self.cache)
        self.assertIn("summary-1", resumed.batches[0])
        self.assertIn("later", resumed.batches[0])
        self.assertNotIn("A" * 40000, resumed.batches[0])
        messages[0].content = "different branch"
        other = Script(["stop"])
        await generate_summary(other, MODEL, messages, AbortSignal(), checkpoint=self.cache)
        self.assertNotIn("summary-1", other.batches[0])
        self.assertIn("different branch", other.batches[0])

    async def test_abort_does_not_publish_or_defer(self):
        signal = AbortSignal()
        with self.assertRaises(AgentAbortedError):
            await generate_summary(Script(["stop"]), MODEL, [UserMessage(content="data", timestamp=0)],
                                   signal, checkpoint=self.cache, progress=lambda _: signal.abort())
        self.assertFalse(self.cache.exists())
