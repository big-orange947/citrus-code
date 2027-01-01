import asyncio
import base64
import os
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from citrus_code.ai.providers.anthropic_messages import build_anthropic_request
from citrus_code.ai.providers.chat_completions import to_chat_message
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import ImageContent, ModelContext, UserMessage
from citrus_code.cli import clipboard
from citrus_code.cli.clipboard import ImageDraft, read_clipboard
from citrus_code.cli.render import Console, message_text
from citrus_code.cli.session_files import recent_sessions
from citrus_code.cli.terminal import InteractiveTerminal, run_turn
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager


class ClipboardTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.image = ImageContent(data="iVBORw0KGgo=", mime_type="image/png")
        self.provider = FakeProvider(["ok"], delay_seconds=0)
        self.model = self.provider.get_models()[0].model_copy(update={"supports_images": True})
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.manager = SessionManager.create(self.root, self.root / "test.jsonl")
        self.session = CodingSession(self.provider, self.model, [], self.manager, auto_compact=False)
        self.console = Console()
        self.console.rich.file = StringIO()

    @unittest.skipUnless(os.name == "nt", "Windows Forms")
    def test_windows_clipboard_conversion_with_in_memory_data_object(self):
        # Exercise the real PowerShell conversion without reading or changing the system clipboard.
        for kind, content in (("Bitmap", "(New-Object Drawing.Bitmap 3,2)"),
                              ("UnicodeText", "'hello'")):
            script = clipboard._READ.replace(
                "$clip = [Windows.Forms.Clipboard]::GetDataObject()",
                f"$clip = New-Object Windows.Forms.DataObject\n$clip.SetData('{kind}', {content})")
            with patch.object(clipboard, "_READ", script):
                result = read_clipboard(True)
            if kind == "Bitmap":
                self.assertEqual(result.mime_type, "image/png")
                data = base64.b64decode(result.data, validate=True)
                self.assertEqual(data[16:24], bytes.fromhex("0000000300000002"))
            else:
                self.assertEqual(result, "hello")

    def test_markers_and_deleted_attachments(self):
        draft = ImageDraft()
        first = draft.add(self.image, "")
        second = draft.add(self.image, first)
        text = "before" + second + "after"
        content = draft.compose(text, text + " extra " + first)
        self.assertEqual(content[0].text, "before")
        self.assertEqual(content[1], self.image)
        self.assertEqual(content[2].text, "after extra " + first)
        self.assertEqual(ImageDraft().compose(first, first), first)

    async def test_image_round_trip_and_provider_conversion(self):
        draft = ImageDraft()
        marker = draft.add(self.image, "")
        text = "看一下" + marker
        outcome = await run_turn(self.session, self.console, draft.compose(text, text))
        self.assertEqual(outcome.exit_code, 0)
        loaded = SessionManager.load(self.manager.file_path)
        user = loaded.build_context().messages[0]
        self.assertEqual(loaded.current_task(), (text, "stop"))
        self.assertEqual(recent_sessions(self.root)[0].title, text)
        self.assertEqual(message_text(user), text)
        self.assertNotIn(self.image.data, self.console.rich.file.getvalue())
        chat = to_chat_message(user, supports_images=True)
        self.assertTrue(chat["content"][1]["image_url"]["url"].endswith(self.image.data))
        native = build_anthropic_request(self.model, ModelContext(messages=[user]), None)
        self.assertEqual(native["messages"][0]["content"][1]["source"]["data"], self.image.data)

    async def test_steering_can_carry_an_image(self):
        self.session.steer([self.image])
        await run_turn(self.session, self.console, "first")
        user = self.manager.build_context().messages[1]
        self.assertIsInstance(user, UserMessage)
        self.assertEqual(user.content, [self.image])
        self.assertIn("[图片 1]", self.console.rich.file.getvalue())

    @unittest.skipUnless(os.name == "nt", "Windows key bindings")
    async def test_paste_shortcuts_and_backspace_in_terminal(self):
        terminal = InteractiveTerminal(self.session, self.console)
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), patch(
            "citrus_code.cli.terminal.read_clipboard", return_value=self.image,
        ) as read:
            runner = asyncio.create_task(terminal.run())
            try:
                await asyncio.sleep(0.2)
                pipe.send_text("look\x1bv")
                await asyncio.sleep(0.25)
                pipe.send_text("\x08\x16")
                await asyncio.sleep(0.25)
                self.assertEqual(read.call_count, 2)
                self.assertIsNone(self.manager.current_task())
                pipe.send_text("\r")
                for _ in range(50):
                    if self.manager.current_task() == ("look[图片 1]", "stop"):
                        break
                    await asyncio.sleep(0.05)
                self.assertEqual(self.manager.current_task(), ("look[图片 1]", "stop"))
            finally:
                pipe.send_text("/exit\r")
                await asyncio.wait_for(runner, 4)
