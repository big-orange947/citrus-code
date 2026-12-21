import json
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from citrus_code.coding.memory import MemoryStore, RecallTool, RememberTool, LIMIT
from citrus_code.coding.memory_review import MemoryReview
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.ai.events import DoneEvent
from citrus_code.ai.types import AssistantMessage, TextContent, UserMessage
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.cli.main import parse_options, run_application
from citrus_code.cli.terminal import InteractiveTerminal
from citrus_code.cli.render import Console


class MemoryTest(unittest.IsolatedAsyncioTestCase):
    async def test_review_checkpoints_only_after_valid_output(self):
        class ReviewProvider(FakeProvider):
            def __init__(self):
                super().__init__([], delay_seconds=0)
                self.bad = True
                self.calls = 0

            async def stream(self, model, context, options=None):
                self.calls += 1
                data = context.messages[-1].content.split("\n", 1)[1]
                source = json.loads(data)[0]["id"]
                text = "bad json" if self.bad else json.dumps({"candidates": [{"scope": "project", "content": "使用 uv", "source_entry": source}]}, ensure_ascii=False)
                yield DoneEvent(reason="stop", message=AssistantMessage(content=[TextContent(text=text)],
                    api=model.api, provider=model.provider, model=model.id, usage=None, stop_reason="stop", timestamp=0))

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manager = SessionManager.create(root, root / "session.jsonl")
            provider = ReviewProvider()
            session = CodingSession(provider, provider.get_models()[0], [], manager, system_prompt="test", auto_compact=False)
            entry = manager.append_message(UserMessage(content="项目用 uv", timestamp=1), task_start=True)
            review = MemoryReview(session)
            with self.assertRaises(ValueError):
                await review.review()
            self.assertFalse(review.path.exists())
            provider.bad = False
            self.assertEqual(await review.review(), 1)
            self.assertEqual(review.load()["candidates"][0]["source_entry"], entry)
            self.assertEqual(await review.review(), 0)
            self.assertEqual(provider.calls, 2)
            console = Console()
            console.rich.file = StringIO()
            terminal = InteractiveTerminal(session, console)
            candidate = review.load()["candidates"][0]["id"]
            await terminal._command("/memory pending")
            self.assertIn(candidate, console.rich.file.getvalue())
            await terminal._command("/memory approve " + candidate)
            self.assertEqual(review.load()["candidates"][0]["status"], "approved")
            self.assertIn("使用 uv", (root / ".citrus-code" / "memory" / "memory_summary.md").read_text(encoding="utf-8"))

    async def test_explicit_memory_saved_and_deduplicated(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            store = MemoryStore(root, root / "user")
            manager = SessionManager.create(root, root / "session.jsonl")
            manager.append_message(UserMessage(content="记住项目使用 uv", timestamp=1), task_start=True)
            tool = RememberTool(store, manager)
            await tool.execute("a", {"scope": "project", "content": "使用 uv"})
            await tool.execute("b", {"scope": "project", "content": "使用 uv"})
            self.assertEqual((store.roots[1] / "memory_summary.md").read_text(encoding="utf-8").count("使用 uv"), 1)
            self.assertIn(manager.header.id, store.snapshot())

    async def test_resume_uses_original_snapshot(self):
        class RecordingProvider(FakeProvider):
            def __init__(self):
                super().__init__(["完成"], delay_seconds=0)
                self.prompts = []

            async def stream(self, model, context, options=None):
                self.prompts.append(context.messages[0].content)
                async for event in super().stream(model, context, options):
                    yield event

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            memory = root / ".citrus-code" / "memory"
            memory.mkdir(parents=True)
            summary = memory / "memory_summary.md"
            summary.write_text("旧记忆", encoding="utf-8")
            provider = RecordingProvider()
            with patch.object(sys.modules["citrus_code.cli.main"], "FakeProvider", return_value=provider):
                self.assertEqual(await run_application(parse_options(["--fake", "--cwd", str(root), "开始"])), 0)
                path = next((root / ".citrus-code" / "sessions").glob("*.jsonl"))
                summary.write_text("新记忆", encoding="utf-8")
                self.assertEqual(await run_application(parse_options(["--fake", "--resume", str(path), "继续"])), 0)
            self.assertIn("旧记忆", provider.prompts[0])
            self.assertIn("旧记忆", provider.prompts[1])
            self.assertNotIn("新记忆", provider.prompts[1])

    async def test_snapshot_search_and_project_session_scope(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            user = root / "user"
            project = root / "project"
            store = MemoryStore(project, user)
            user.mkdir()
            (user / "memory_summary.md").write_text("偏好中文", encoding="utf-8")
            local = project / ".citrus-code" / "memory"
            local.mkdir(parents=True)
            (local / "memory_summary.md").write_text("使用 uv", encoding="utf-8")
            (local / "details.md").write_text("恢复工具之前核对状态", encoding="utf-8")
            self.assertIn("偏好中文", store.snapshot())
            self.assertIn("使用 uv", store.snapshot())
            result = await RecallTool(store).execute("1", {"query": "核对状态"})
            self.assertIn("details.md:1", result.content[0].text)
            sessions = project / ".citrus-code" / "sessions"
            sessions.mkdir()
            (sessions / "one.jsonl").write_text(json.dumps({"type": "message", "message": {
                "role": "user", "content": "之前讨论恢复机制"}}, ensure_ascii=False) + "\n", encoding="utf-8")
            result = await RecallTool(store, sessions=True).execute("2", {"query": "恢复"})
            self.assertIn("one.jsonl:1", result.content[0].text)
            (user / "memory_summary.md").write_text("x" * (LIMIT + 10), encoding="utf-8")
            self.assertIn("已截断", store.snapshot())


if __name__ == "__main__":
    unittest.main()
