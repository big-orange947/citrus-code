"""One parent-only tool for inspecting and steering existing child tasks."""
import json
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, field_validator

from ..agent.types import ToolExecutionResult
from ..ai.types import TextContent, ToolDefinition
from .subagent_manager import MAX_MESSAGE_LENGTH, MAX_SUBAGENTS, ChildTask, SubagentManager


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class ListAction(Action):
    action: Literal["list"]


class TargetAction(Action):
    agent_id: int = Field(gt=0)


class StatusAction(TargetAction):
    action: Literal["status"]


class CancelAction(TargetAction):
    action: Literal["cancel"]


class SendAction(TargetAction):
    action: Literal["send"]
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)


class WaitAction(Action):
    action: Literal["wait"]
    agent_ids: list[Annotated[int, Field(gt=0)]] = Field(min_length=1, max_length=MAX_SUBAGENTS)
    mode: Literal["any", "all"] = "all"
    timeout: int = Field(default=60, ge=1, le=600)

    @field_validator("agent_ids")
    @classmethod
    def unique(cls, numbers: list[int]) -> list[int]:
        if len(numbers) != len(set(numbers)):
            raise ValueError("agent_ids 不能重复")
        return numbers


_REQUEST = TypeAdapter(Annotated[
    Union[ListAction, StatusAction, SendAction, CancelAction, WaitAction],
    Field(discriminator="action"),
])


def _summary(record: ChildTask) -> dict[str, JsonValue]:
    return {"agent_id": record.number, "description": record.description,
            "status": record.status, "elapsed": round(record.elapsed, 1)}


def _status(record: ChildTask) -> dict[str, JsonValue]:
    result = _summary(record)
    result.update({
        "subagent_type": record.kind, "phase": record.phase, "turns": record.turns, "tool_calls": record.tool_calls,
        "active_tools": list(record.active_tools.values()),
        "isolation": "worktree" if record.worktree else "shared",
        "changed_files": list(record.changed_files),
        "messages": {"sent": record.sent, "delivered_through": record.delivered,
                     "queued" if record.accepts_messages else "undelivered": record.sent - record.delivered},
    })
    if record.usage is not None:
        result["usage"] = record.usage.model_dump(exclude_none=True)
    if record.progress is not None:
        steps = record.progress.steps
        result["progress"] = {
            "completed": sum(s.status == "completed" for s in steps), "total": len(steps),
            "current": next((s.description for s in steps if s.status == "in_progress"), None),
            "blocked": [s.description for s in steps if s.status == "blocked"],
        }
    return result


class AgentControlTool:
    name = "agent_control"
    description = (
        "Manage existing child tasks in this session. list: overview. status: agent_id. "
        "send: agent_id and message (queued until accepted, check delivered_through). "
        "cancel: agent_id, does not roll back shared edits. wait: agent_ids, optional mode and timeout "
        "in seconds. Returns ready, steered or timeout without cancelling children. "
        "Results arrive separately. Avoid polling. Supply only fields for the chosen action."
    )

    def __init__(self, manager: SubagentManager) -> None:
        self.manager = manager
        # Keep the provider schema flat. Validate the exact action shape locally.
        properties = {}
        actions = []
        for model in (ListAction, StatusAction, SendAction, CancelAction, WaitAction):
            fields = model.model_json_schema()["properties"]
            actions.append(fields.pop("action")["const"])
            properties.update(fields)
        self._definition = ToolDefinition(name=self.name, description=self.description, parameters={
            "type": "object", "additionalProperties": False, "required": ["action"],
            "properties": {"action": {"type": "string", "enum": actions}, **properties},
        })

    def get_definition(self) -> ToolDefinition:
        return self._definition.model_copy(deep=True)

    async def execute(self, tool_call_id: str, arguments: dict[str, JsonValue]) -> ToolExecutionResult:
        request = _REQUEST.validate_python(arguments)
        result: dict[str, JsonValue]
        if isinstance(request, ListAction):
            result = {"agents": [_summary(record) for record in self.manager.list()]}
        elif isinstance(request, StatusAction):
            result = _status(self.manager.get(request.agent_id))
        elif isinstance(request, SendAction):
            sequence = self.manager.send(request.agent_id, request.message)
            result = {"agent_id": request.agent_id, "message_id": sequence, "status": "queued"}
        elif isinstance(request, CancelAction):
            await self.manager.cancel(request.agent_id)
            result = _status(self.manager.get(request.agent_id))
            result["rollback"] = False
        else:
            reason = await self.manager.wait_for(request.agent_ids, request.mode, request.timeout)
            result = {"reason": reason, "agents": [_summary(self.manager.get(n)) for n in request.agent_ids]}
        return ToolExecutionResult(content=[TextContent(text=json.dumps(result, ensure_ascii=False))])
