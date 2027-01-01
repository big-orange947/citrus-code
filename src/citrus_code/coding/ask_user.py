"""Collect user decisions as a single tool result, with an independent deadline per question."""
import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Annotated, Optional

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from ..agent.types import ToolExecutionResult
from ..ai.types import TextContent, ToolDefinition

QUESTION_TIMEOUT = 150


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=240)
    options: list[Annotated[str, Field(min_length=1, max_length=100)]] = Field(
        default_factory=list, max_length=5, description="2–5 distinct choices. Omit for a free-text question.",
    )
    recommended: Optional[int] = Field(default=None, ge=1, le=5, description="Optional 1-based option number.")

    @model_validator(mode="after")
    def check_options(self) -> "Question":
        if len(self.options) == 1 or len(set(self.options)) != len(self.options):
            raise ValueError("Provide 2–5 distinct options or omit options")
        if self.recommended is not None and self.recommended > len(self.options):
            raise ValueError("recommended must refer to an existing option, starting at 1")
        if any(not text.isprintable() for text in [self.question, *self.options]):
            raise ValueError("Use one line of plain text for each question and option")
        return self


class AskArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    questions: list[Question] = Field(min_length=1, max_length=3)


class AskUserTool:
    name = "ask_user"
    description = (
        "Ask the user 1–3 related questions together when their choices materially affect the task. "
        "They may select an option or type an answer. Each question has 150 seconds. "
        "Call alone, before actions that depend on the answers."
    )

    def __init__(self, ask: Callable[[Question, int, int, float], Awaitable[str]]) -> None:
        self.ask = ask

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(name=self.name, description=self.description, parameters=AskArguments.model_json_schema())

    async def execute(self, tool_call_id: str, arguments: dict[str, JsonValue]) -> ToolExecutionResult:
        questions = AskArguments.model_validate(arguments).questions
        responses = []
        for index, question in enumerate(questions, 1):
            deadline = asyncio.get_running_loop().time() + QUESTION_TIMEOUT
            try:
                answer = await asyncio.wait_for(
                    self.ask(question, index, len(questions), deadline), timeout=QUESTION_TIMEOUT,
                )
                responses.append({"question": question.question, "status": "answered", "answer": answer})
            except asyncio.TimeoutError:
                responses.append({"question": question.question, "status": "timed_out", "answer": None})
        data = {"responses": responses}
        if any(item["status"] == "timed_out" for item in responses):
            data["instruction"] = "超时题未获用户回复。根据已有要求自行判断并继续，不要重复追问。超时不代表用户授权。"
        return ToolExecutionResult(content=[TextContent(text=json.dumps(data, ensure_ascii=False))])
