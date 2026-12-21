import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, TextContent, ToolCall, Usage
from citrus_code.coding.compaction.recall import ToolResultRecall
from citrus_code.coding.session import CompactionEntry, SessionManager
from citrus_code.coding.compaction.summarize import SUMMARY_SYSTEM_PROMPT
from evals.__main__ import BudgetProvider, classify_run
from evals.compaction import ADAPTER, grade, run_compaction


class EvidenceReader(FakeProvider):
    """Produce a fixed reply only from evidence visible in this request."""

    async def stream(self, model, context, options=None):
        if model != self.get_models()[0]:
            raise ValueError("Transport received a modified model specification")
        visible = any(ADAPTER in message.model_dump_json() for message in context.messages)
        call = None
        if context.messages[0].content == SUMMARY_SYSTEM_PROMPT:
            text = f"The adapter is {ADAPTER}." if visible else "No adapter recorded."
        elif not visible and any("You may consult archived" in m.model_dump_json() for m in context.messages):
            assert ToolResultRecall.name in {tool.name for tool in context.tools}
            call = ToolCall(id="lookup-1", name=ToolResultRecall.name, arguments={"keyword": "adapter"})
        else:
            text = json.dumps({"ticket": "ZX-493", "adapter": ADAPTER if visible else None,
                               "retries": 7})
        reason = "toolUse" if call else "stop"
        yield DoneEvent(reason=reason, message=AssistantMessage(
            content=[call] if call else [TextContent(text=text)], model=model.id, api=model.api, provider=model.provider,
            stop_reason=reason, timestamp=0, usage=Usage(input_tokens=25, output_tokens=5, total_tokens=30),
        ))


class CompactionEvaluationTest(unittest.IsolatedAsyncioTestCase):
    async def test_checkpoint_retention_and_tool_output_truncation(self):
        provider = EvidenceReader([], delay_seconds=0)
        budget = BudgetProvider(provider, 30, 10000, 1000)
        args = SimpleNamespace(case=None, max_tasks=3, max_output_tokens=1000, timeout=20)
        with tempfile.TemporaryDirectory() as folder:
            rows = await run_compaction(args, Path(folder), budget, provider.get_models()[0], classify_run)
        self.assertEqual(len(rows), 6)
        for row in rows:
            with self.subTest(case=row["id"]):
                missing = row["id"] == "middle-on"
                self.assertEqual(row["status"], "failed" if missing else "passed")
                self.assertEqual(row["checks"]["old_evidence"], not missing)
                for check in ("user_constraints", "recent_evidence", "expected_checkpoint",
                              "originals_retained", "reload_matches"):
                    self.assertTrue(row["checks"][check])
                summary = [call for call in row["calls"] if call["phase"] == "summary"]
                self.assertEqual(bool(summary), row["auto_compact"])
                if summary:
                    self.assertEqual(any(call["adapter_visible"] for call in summary), not missing)
                self.assertEqual(row["total_tokens"], len(row["calls"]) * 30)

    def test_grader_separates_constraints_from_evidence(self):
        result = grade(json.dumps({"ticket": "wrong", "adapter": ADAPTER, "retries": "7"}))
        self.assertEqual(result, {"user_constraints": False, "old_evidence": True,
                                  "recent_evidence": False})

    async def test_recall_survives_restart_and_respects_branch(self):
        provider = EvidenceReader([], delay_seconds=0)
        budget = BudgetProvider(provider, 16, 10000, 1000)
        args = SimpleNamespace(case=["middle-recall"], max_tasks=1, max_output_tokens=1000, timeout=20)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            off, on = await run_compaction(args, root, budget, provider.get_models()[0], classify_run)
            self.assertEqual(off["lookups"], [])
            self.assertEqual(on["status"], "passed")
            self.assertTrue(on["checks"]["found_in_archive"])
            manager = SessionManager.load(root / on["id"] / "session.jsonl")
            checkpoint = next(e for e in manager.get_branch() if isinstance(e, CompactionEntry))
            record = next(k for k, v in checkpoint.truncated_sources.items() if "module_0" in v)
            recall = ToolResultRecall(manager)
            query = {"record_id": record, "keyword": "ADAPTER"}
            snippet = (await recall.execute("look", query)).content[0].text
            self.assertIn("57: CONFIG active_adapter_id=" + ADAPTER, snippet)
            self.assertEqual(len(snippet.splitlines()), 4)
            manager.checkout(checkpoint.parent_id)
            self.assertFalse(recall.is_available())
            with self.assertRaisesRegex(ValueError, "Unknown archived record"):
                await recall.execute("other", query)
