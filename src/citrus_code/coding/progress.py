"""Structured progress updates carried by ordinary durable tool results."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from ..agent.types import ToolExecutionResult
from ..ai.types import TextContent, ToolDefinition, ToolResultMessage


class ProgressStep(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    description: str = Field(min_length=1, max_length=160)
    status: Literal["pending", "in_progress", "completed", "blocked"]


class ProgressUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    steps: list[ProgressStep] = Field(min_length=1, max_length=10)

    @model_validator(mode="after")
    def validate_steps(self) -> "ProgressUpdate":
        if sum(step.status == "in_progress" for step in self.steps) > 1:
            raise ValueError("Only one step can be in progress")
        if len({step.description for step in self.steps}) != len(self.steps):
            raise ValueError("Step descriptions must be unique")
        return self


class ProgressTool:
    name = "update_progress"
    description = (
        "Update the current task progress for a complex task. Provide the complete current list of "
        "1-10 steps and their statuses. Mark at most one in_progress. Use only when useful; "
        "update after meaningful changes. Do not claim work is completed without evidence."
    )

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(name=self.name, description=self.description, parameters=ProgressUpdate.model_json_schema())

    async def execute(self, tool_call_id: str, arguments: dict[str, JsonValue]) -> ToolExecutionResult:
        progress = ProgressUpdate.model_validate(arguments)
        return ToolExecutionResult(content=[TextContent(text=progress.model_dump_json())])


def parse_progress(message: ToolResultMessage) -> Optional[ProgressUpdate]:
    if message.tool_name != ProgressTool.name or message.is_error or len(message.content) != 1:
        return None
    content = message.content[0]
    if not isinstance(content, TextContent):
        return None
    try:
        return ProgressUpdate.model_validate_json(content.text)
    except ValidationError:
        return None
