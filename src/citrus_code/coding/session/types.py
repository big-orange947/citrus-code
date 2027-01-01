from typing import Optional, Union
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...ai.types import Message


class SessionRecord(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        populate_by_name=True,
    )


class SessionHeader(SessionRecord):
    type: Literal["session"] = "session"

    version: Literal[1, 2] = 2

    id: str = Field(min_length=1)
    timestamp: int = Field(ge=0)
    cwd: str = Field(min_length=1)


class SessionEntryBase(SessionRecord):
    id: str = Field(min_length=1)

    parent_id: Optional[str] = Field(
        alias="parentId",
    )

    timestamp: int = Field(ge=0)


class SessionMessageEntry(SessionEntryBase):
    type: Literal["message"] = "message"

    message: Message
    task_start: bool = Field(default=False, alias="taskStart")


class CompactionEntry(SessionEntryBase):
    type: Literal["compaction"] = "compaction"
    summary: str = Field(min_length=1)
    retained_entry_ids: list[str] = Field(alias="retainedEntryIds", min_length=1)
    truncated_sources: dict[str, str] = Field(default_factory=dict, alias="truncatedSources")
    tokens_before: int = Field(alias="tokensBefore", ge=0)
    tokens_after: int = Field(alias="tokensAfter", ge=0)


class ContextMessageEntry(BaseModel):
    """A message in the active projection, including a synthetic summary."""

    model_config = ConfigDict(extra="forbid")
    id: str
    message: Message
    task_start: bool = False
    is_summary: bool = False


class ModelChangeEntry(SessionEntryBase):
    type: Literal["model_change"] = "model_change"

    provider: str = Field(min_length=1)

    model_id: str = Field(
        alias="modelId",
        min_length=1,
    )


class RuntimeEntry(SessionEntryBase):
    """Durable task or tool execution boundary, excluded from model messages."""

    type: Literal["runtime"] = "runtime"
    kind: Literal["tool_intent", "task_end", "task_resume"]
    call_id: Optional[str] = Field(default=None, alias="callId")
    reason: Optional[Literal["stop", "length", "error", "aborted", "max_turns", "interrupted"]] = None

    @model_validator(mode="after")
    def validate_fields(self) -> "RuntimeEntry":
        if self.kind == "tool_intent" and (not self.call_id or self.reason is not None):
            raise ValueError("Invalid tool intent")
        if self.kind == "task_end" and (self.call_id is not None or self.reason is None):
            raise ValueError("Invalid task end")
        if self.kind == "task_resume" and (self.call_id is not None or self.reason is not None):
            raise ValueError("Invalid task resume")
        return self


class SessionCursorEntry(SessionRecord):
    """Persist the selected branch tip without creating a new tree node."""

    type: Literal["cursor"] = "cursor"
    entry_id: Optional[str] = Field(alias="entryId")
    timestamp: int = Field(ge=0)


SessionEntry = Annotated[
    Union[SessionMessageEntry, ModelChangeEntry, CompactionEntry, RuntimeEntry],
    Field(discriminator="type"),
]


SessionLogEntry = Annotated[
    Union[SessionMessageEntry, ModelChangeEntry, CompactionEntry, RuntimeEntry, SessionCursorEntry],
    Field(discriminator="type"),
]


SessionFileEntry = Annotated[
    Union[
        SessionHeader,
        SessionMessageEntry,
        ModelChangeEntry,
        CompactionEntry,
        RuntimeEntry,
        SessionCursorEntry,
    ],
    Field(discriminator="type"),
]


class SessionContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[Message]

    provider: Optional[str] = None
    model_id: Optional[str] = None
