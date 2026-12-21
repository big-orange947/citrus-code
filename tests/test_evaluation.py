import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, ModelContext, TextContent, ToolCall, ToolResultMessage, Usage
from evals.__main__ import BudgetExceeded, BudgetProvider, classify_run, live, validate
from evals.cases import CASES
from evals.crash import crash_case
from evals.memory_ablation import TARGET, grade_memory, run_memory


class EvaluationTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_process_kill_and_resume_at_side_effect_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            for point in ("after-intent", "mid-tool", "before-result"):
                result = await asyncio.to_thread(crash_case, Path(folder), point)
                self.assertEqual(result["status"], "passed")

    async def test_memory_probe_uses_fresh_contexts_and_shared_budget(self):
        class RecallProvider(FakeProvider):
            def __init__(self):
                super().__init__([], delay_seconds=0)
                self.contexts = []

            async def stream(self, model, context, options=None):
                self.contexts.append(context.model_copy(deep=True))
                memory = context.messages[0].content
                prompt = context.messages[-1].content
                filename = "latest-build.txt" if "latest-build.txt" in prompt else TARGET if TARGET in memory else None
                text = '{"action":"clarify","filename":null}' if filename is None else '{"action":"use","filename":"' + filename + '"}'
                yield DoneEvent(reason="stop", message=AssistantMessage(content=[TextContent(text=text)],
                    api=model.api, provider=model.provider, model=model.id, usage=Usage(input_tokens=4, output_tokens=2,
                    total_tokens=6), stop_reason="stop", timestamp=0))

        provider = RecallProvider()
        budget = BudgetProvider(provider, 4, 100, 50)
        args = SimpleNamespace(case=None, max_tasks=4, max_output_tokens=50, timeout=10)
        with tempfile.TemporaryDirectory() as folder:
            results = await run_memory(args, Path(folder), budget, provider.get_models()[0], classify_run)
        self.assertEqual([r["status"] for r in results], ["passed"] * 4)
        self.assertTrue(all(len(context.messages) == 2 for context in provider.contexts))
        self.assertNotIn(TARGET, provider.contexts[0].messages[0].content)
        self.assertIn(TARGET, provider.contexts[1].messages[0].content)
        self.assertNotIn("memory-on", provider.contexts[1].messages[0].content)
        self.assertEqual(budget.calls, 4)
        self.assertFalse(grade_memory("memory-override", '{"action":"use","filename":"' + TARGET + '"}')["decision_correct"])
        with tempfile.TemporaryDirectory() as folder:
            limited = BudgetProvider(RecallProvider(), 1, 100, 50)
            results = await run_memory(args, Path(folder), limited, provider.get_models()[0], classify_run)
            self.assertEqual([r["status"] for r in results[1:]], ["not_run_budget"] * 3)

    async def test_turn_limit_is_not_reported_as_agent_failure(self):
        self.assertEqual(classify_run(SimpleNamespace(reason="max_turns"), None, False, True), "budget_exhausted")
        self.assertEqual(classify_run(SimpleNamespace(reason="stop"), None, False, True), "passed")
        self.assertEqual(classify_run(SimpleNamespace(reason="length"), None, False, False), "output_limit")

    async def test_live_runner_uses_tools_grades_and_counts_usage_without_network(self):
        class ScriptProvider(FakeProvider):
            async def stream(self, model, context, options=None):
                if any(isinstance(message, ToolResultMessage) for message in context.messages):
                    blocks, reason = [TextContent(text="完成")], "stop"
                else:
                    code = "def parse_config(text):\n return {k.strip(): v.strip() for k,v in (line.split('=',1) for line in text.splitlines())}\n"
                    blocks, reason = [ToolCall(id="w", name="write", arguments={"path": "app.py", "content": code})], "toolUse"
                yield DoneEvent(reason=reason, message=AssistantMessage(content=blocks, api=model.api,
                    provider=model.provider, model=model.id, usage=Usage(input_tokens=4, output_tokens=2, total_tokens=6),
                    stop_reason=reason, timestamp=0))

        provider = ScriptProvider([], delay_seconds=0)
        class FakeController:
            def __init__(self, *args, **kwargs):
                self.settings = SimpleNamespace(providers={"fake": SimpleNamespace(extra_body={})})
            def resolve(self, *args, **kwargs):
                return provider.get_models()[0]
            def provider(self, model):
                return provider

        args = SimpleNamespace(config=None, max_output_tokens=100, model=None, provider=None,
                               max_calls=4, max_tokens=100, max_tasks=1, timeout=10, case=None)
        with tempfile.TemporaryDirectory() as folder, patch("evals.__main__.ModelController", FakeController):
            results, usage = await live(args, Path(folder))
            self.assertEqual(results[0]["status"], "passed")
            self.assertEqual(usage["calls"], 2)
            self.assertEqual(usage["input_tokens"], 8)
            self.assertTrue((Path(folder) / "empty-config" / "changes.diff").is_file())

    async def test_grader_rejects_baselines_and_accepts_solutions(self):
        solutions = {
            "empty-config": "def parse_config(text):\n return dict(line.strip().split('=', 1) for line in []) if False else {k.strip():v.strip() for k,v in (line.split('=',1) for line in text.splitlines())}\n",
            "deduplicate": "def unique(items):\n return list(dict.fromkeys(items))\n",
            "clamp": "def clamp(value, low, high):\n return max(low, min(high, value))\n",
            "mean": "def mean(values):\n return sum(values)/len(values) if values else None\n",
            "cross-file": "from helper import normalize\ndef display(value):\n return 'ID:' + normalize(value)\n",
            "pagination": "def page(items, offset, limit):\n return items[offset:offset+limit]\n",
        }
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            for case in CASES:
                with self.subTest(case=case.id):
                    (workspace / "app.py").write_text(case.source, encoding="utf-8")
                    for name, content in case.extra_files:
                        (workspace / name).write_text(content, encoding="utf-8")
                    self.assertFalse(validate(case, workspace)[0])
                    (workspace / "app.py").write_text(solutions[case.id], encoding="utf-8")
                    if case.id == "cross-file":
                        (workspace / "helper.py").write_text("def normalize(value):\n return value.strip().lower()\n", encoding="utf-8")
                    ok, log = validate(case, workspace)
                    self.assertTrue(ok, log)

    async def test_token_and_call_budget(self):
        class UsageProvider(FakeProvider):
            async def stream(self, model, context, options=None):
                yield DoneEvent(reason="stop", message=AssistantMessage(content=[TextContent(text="ok")],
                    api=model.api, provider=model.provider, model=model.id, usage=Usage(input_tokens=4,
                    output_tokens=2, total_tokens=6), stop_reason="stop", timestamp=0))

        provider = UsageProvider([], delay_seconds=0)
        budget = BudgetProvider(provider, max_calls=3, max_tokens=6, max_output=10)
        model = provider.get_models()[0]
        self.assertEqual(len([event async for event in budget.stream(model, ModelContext(messages=[]))]), 1)
        self.assertEqual((budget.input_tokens, budget.output_tokens), (4, 2))
        with self.assertRaises(BudgetExceeded):
            _ = [event async for event in budget.stream(model, ModelContext(messages=[]))]
        self.assertEqual(budget.stopped, "token_budget")

    async def test_missing_usage_stops_next_call(self):
        provider = FakeProvider(["ok"], delay_seconds=0)
        budget = BudgetProvider(provider, max_calls=2, max_tokens=100, max_output=10)
        model = provider.get_models()[0]
        _ = [event async for event in budget.stream(model, ModelContext(messages=[]))]
        with self.assertRaises(BudgetExceeded):
            _ = [event async for event in budget.stream(model, ModelContext(messages=[]))]
        self.assertTrue(budget.unknown_usage)


if __name__ == "__main__":
    unittest.main()
