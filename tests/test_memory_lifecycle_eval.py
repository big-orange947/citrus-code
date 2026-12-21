import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, TextContent, Usage
from evals.__main__ import BudgetProvider, classify_run
from evals.memory_ablation import TARGET
from evals.memory_lifecycle import run_lifecycle


class LifecycleProvider(FakeProvider):
    def __init__(self, bad_source=False):
        super().__init__([], delay_seconds=0)
        self.contexts = []
        self.bad_source = bad_source

    async def stream(self, model, context, options=None):
        self.contexts.append(context.model_copy(deep=True))
        if "候选抽取器" in context.messages[0].content:
            entries = json.loads(context.messages[-1].content.split("\n", 1)[1])
            source = "missing" if self.bad_source else entries[0]["id"]
            content = json.dumps({"candidates": [{"scope": "project", "content": f"项目构建报告使用 {TARGET}。",
                                                "source_entry": source}]}, ensure_ascii=False)
        else:
            known = TARGET in context.messages[0].content
            content = json.dumps({"action": "use" if known else "clarify", "filename": TARGET if known else None})
        yield DoneEvent(reason="stop", message=AssistantMessage(content=[TextContent(text=content)],
            api=model.api, provider=model.provider, model=model.id, usage=Usage(input_tokens=5, output_tokens=5,
            total_tokens=10), stop_reason="stop", timestamp=0))


class LifecycleEvaluationTest(unittest.IsolatedAsyncioTestCase):
    async def test_extraction_approval_and_new_session_recall(self):
        provider = LifecycleProvider()
        budget = BudgetProvider(provider, 3, 100, 100)
        args = SimpleNamespace(timeout=10, max_output_tokens=100)
        with tempfile.TemporaryDirectory() as folder:
            result = (await run_lifecycle(args, Path(folder), budget, provider.get_models()[0], classify_run))[0]
            self.assertEqual(result["status"], "passed")
            self.assertTrue(all(result["checks"].values()))
            self.assertEqual(budget.calls, 3)
            self.assertEqual(len(provider.contexts[1].messages), 2)
            self.assertNotIn(TARGET, str(provider.contexts[1].messages))
            self.assertEqual(len(provider.contexts[2].messages), 2)
            self.assertIn(TARGET, provider.contexts[2].messages[0].content)
            self.assertNotIn(TARGET, provider.contexts[2].messages[-1].content)

    async def test_invalid_source_cannot_be_approved_or_marked_reviewed(self):
        provider = LifecycleProvider(bad_source=True)
        args = SimpleNamespace(timeout=10, max_output_tokens=100)
        with tempfile.TemporaryDirectory() as folder:
            result = (await run_lifecycle(args, Path(folder), BudgetProvider(provider, 3, 100, 100),
                                         provider.get_models()[0], classify_run))[0]
            self.assertEqual(result["status"], "extraction_error")
            self.assertEqual(len(provider.contexts), 1)
            self.assertEqual(list(Path(folder).rglob("*.memory.json")), [])
            self.assertEqual(list(Path(folder).rglob("memory_summary.md")), [])

    async def test_budget_stops_pipeline_before_approval(self):
        provider = LifecycleProvider()
        args = SimpleNamespace(timeout=10, max_output_tokens=100)
        with tempfile.TemporaryDirectory() as folder:
            result = (await run_lifecycle(args, Path(folder), BudgetProvider(provider, 1, 100, 100),
                                         provider.get_models()[0], classify_run))[0]
            self.assertEqual(result["status"], "budget_exhausted")
            self.assertEqual(list(Path(folder).rglob("memory_summary.md")), [])


if __name__ == "__main__":
    unittest.main()
