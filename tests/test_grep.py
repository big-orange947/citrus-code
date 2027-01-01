import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from citrus_code.coding.tools.grep import GrepTool
from citrus_code.coding.tools.local_search import LocalSearchOperations
from citrus_code.coding.tools.operations import SearchMatch
from citrus_code.coding.tools.processes import find_executable


class GrepWorkspaceTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        try:
            find_executable("rg")
        except FileNotFoundError as exc:
            self.skipTest(str(exc))
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.tool = GrepTool(self.root)
        (self.root / ".gitignore").write_text(".local/\n", encoding="utf-8")
        for name in (
            "src/code.py", ".hidden/example.py", ".local/db.txt", "nested/.git/config",
            ".citrus-code/sessions/chat.jsonl", ".citrus-code/sessions/chat.jsonl.lock",
            "nested/.citrus-code/sessions/child.jsonl.lock", "package.lock",
        ):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("needle\n", encoding="utf-8")

    async def test_workspace_without_git_root_respects_ignores_and_skips_sessions(self):
        for filters in ({}, {"glob": "!*.jsonl"}, {"glob": "*.lock"}):
            with self.subTest(filters=filters):
                result = await self.tool.execute("search", {"pattern": "needle", **filters})
                labels = {line.split(":")[0] for line in result.content[0].text.splitlines()}
                expected = {"package.lock"}
                if filters.get("glob") != "*.lock":
                    expected.update({"src/code.py", ".hidden/example.py"})
                self.assertEqual(labels, expected)

    async def test_explicit_session_search_keeps_transcripts_without_lock_files(self):
        result = await self.tool.execute("search", {"path": ".citrus-code/sessions", "pattern": "needle"})
        self.assertEqual(result.content[0].text, "chat.jsonl:1: needle")

    async def test_bad_regex_is_still_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "regex"):
            await self.tool.execute("search", {"pattern": "("})


class GrepTimeoutTest(unittest.IsolatedAsyncioTestCase):
    async def test_deadline_closes_stream_and_never_reports_false_no_matches(self):
        for partial in (False, True):
            closed = asyncio.Event()

            async def slow_search(*args, **kwargs):
                try:
                    if partial:
                        yield SearchMatch("main.py", "main.py", 1, "needle")
                    await asyncio.Event().wait()
                finally:
                    closed.set()

            with self.subTest(partial=partial), patch.object(LocalSearchOperations, "grep", slow_search), \
                    patch("citrus_code.coding.tools.grep.SEARCH_TIMEOUT_SECONDS", 0.05):
                tool = GrepTool(Path.cwd())
                if partial:
                    result = await tool.execute("search", {"pattern": "needle"})
                    self.assertTrue(result.details["timedOut"])
                    self.assertIn("main.py:1: needle", result.content[0].text)
                    self.assertIn("Partial results", result.content[0].text)
                else:
                    with self.assertRaisesRegex(RuntimeError, "timed out"):
                        await tool.execute("search", {"pattern": "needle"})
                self.assertTrue(closed.is_set())
