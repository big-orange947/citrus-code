"""Search the recorded text of truncated results on this session branch."""
import asyncio
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from ...agent.types import ToolExecutionResult
from ...ai.types import TextContent, ToolDefinition, ToolResultMessage
from ..session import CompactionEntry, SessionManager, SessionMessageEntry
from .summarize import tool_result_text


class RecallArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    keyword: str = Field(min_length=1, max_length=160, description="Literal text to find, case insensitive.")
    record_id: Optional[str] = Field(default=None, description="Optional session entry ID from the summary.")


class ToolResultRecall:
    name = "recall_tool_result"
    description = ("Search omitted historical tool output on the current session branch by keyword. "
                   "Omit record_id to search all archived sources. Returns up to three matching "
                   "lines with nearby text from the recorded output, even if files have changed.")

    def __init__(self, manager: SessionManager):
        self.manager = manager

    def get_definition(self):
        return ToolDefinition(name=self.name, description=self.description,
                              parameters=RecallArguments.model_json_schema())

    def is_available(self) -> bool:
        return self.manager.has_archived_tool_output()

    async def execute(self, tool_call_id, arguments):
        return await asyncio.to_thread(self._search, RecallArguments.model_validate(arguments))

    def _search(self, args):
        branch = self.manager.get_branch()
        sources = {}
        for entry in branch:
            if isinstance(entry, CompactionEntry):
                sources.update(entry.truncated_sources)
        if args.record_id is not None and args.record_id not in sources:
            raise ValueError("Unknown archived record ID on the current branch")
        matches = []
        keyword = args.keyword.lower()
        for entry in branch:
            if entry.id not in sources or (args.record_id and args.record_id != entry.id):
                continue
            if not isinstance(entry, SessionMessageEntry) or not isinstance(entry.message, ToolResultMessage):
                continue
            lines = tool_result_text(entry.message).splitlines()
            for index, line in enumerate(lines):
                offset = line.lower().find(keyword)
                if offset < 0:
                    continue
                snippet = [f"{entry.id} ({sources[entry.id]})"]
                for n in range(max(index - 1, 0), min(index + 2, len(lines))):
                    start = max(0, offset - 80) if n == index else 0
                    snippet.append(f"{n+1}: {lines[n][start:start+320]}")
                matches.append("\n".join(snippet))
                if len(matches) == 3:
                    break
            if len(matches) == 3:
                break
        text = "\n\n".join(matches) or "No matching lines in the archived tool output."
        return ToolExecutionResult(content=[TextContent(text=text)])
