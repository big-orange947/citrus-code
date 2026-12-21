import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, TextContent, ToolCall, ToolResultMessage, Usage
from evals.__main__ import BudgetProvider, classify_run
from evals.subagent_ablation import grade_answer, run_subagents

ANSWER = json.dumps({"auth_header": "X-Nebula-Auth", "retry_limit": 4, "sources": ["auth.py", "retry.py"]})


class InvestigationProvider(FakeProvider):
    def __init__(self):
        super().__init__([], delay_seconds=0)
        self.started = 0
        self.ready = asyncio.Event()

    async def stream(self, model, context, options=None):
        has_result = any(isinstance(message, ToolResultMessage) for message in context.messages)
        child = "research subagent" in context.messages[0].content
        delegated = "explore_agents" in {tool.name for tool in context.tools}
        if has_result:
            blocks, reason = [TextContent(text=ANSWER)], "stop"
        elif child:
            self.started += 1
            if self.started == 2:
                self.ready.set()
            await asyncio.wait_for(self.ready.wait(), 3)
            filename = "auth.py" if "auth.py" in context.messages[-1].content else "retry.py"
            blocks, reason = [ToolCall(id="r", name="read", arguments={"path": filename})], "toolUse"
        elif delegated:
            blocks, reason = [ToolCall(id="batch", name="explore_agents", arguments={"tasks": [
                {"task": "读取 auth.py 查明认证头"}, {"task": "读取 retry.py 查明最大尝试次数"}]})], "toolUse"
        else:
            blocks, reason = [ToolCall(id=name, name="read", arguments={"path": name})
                              for name in ("auth.py", "retry.py")], "toolUse"
        yield DoneEvent(reason=reason, message=AssistantMessage(content=blocks, api=model.api,
            provider=model.provider, model=model.id, usage=Usage(input_tokens=5, output_tokens=5, total_tokens=10),
            stop_reason=reason, timestamp=0))


class SubagentEvaluationTest(unittest.IsolatedAsyncioTestCase):
    async def test_reports_real_delegation_concurrency_and_includes_child_usage(self):
        provider = InvestigationProvider()
        budget = BudgetProvider(provider, 10, 1000, 100)
        args = SimpleNamespace(case=None, max_tasks=2, max_output_tokens=100, max_calls=10, timeout=10)
        with tempfile.TemporaryDirectory() as folder:
            rows = await run_subagents(args, Path(folder), budget, provider.get_models()[0], classify_run)
            self.assertEqual([row["status"] for row in rows], ["passed", "passed"])
            self.assertEqual(rows[0]["provider_calls"], 2)
            self.assertEqual(rows[1]["provider_calls"], 6)
            self.assertEqual(rows[1]["input_tokens"], 30)
            self.assertGreaterEqual(rows[1]["peak_model_requests"], 2)
            self.assertEqual(budget.active_requests, 0)

    async def test_shared_budget_stops_next_condition(self):
        provider = InvestigationProvider()
        budget = BudgetProvider(provider, 2, 1000, 100)
        args = SimpleNamespace(case=None, max_tasks=2, max_output_tokens=100, max_calls=2, timeout=10)
        with tempfile.TemporaryDirectory() as folder:
            rows = await run_subagents(args, Path(folder), budget, provider.get_models()[0], classify_run)
            self.assertEqual(rows[0]["status"], "passed")
            self.assertEqual(rows[1]["status"], "not_run_budget")

    async def test_grader_rejects_invalid_source_types(self):
        self.assertFalse(grade_answer('{"auth_header":"X-Nebula-Auth","retry_limit":4,"sources":[{}, "auth.py"]}'))


if __name__ == "__main__":
    unittest.main()
