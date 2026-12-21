"""A child process paused at real durable-runtime boundaries; no network."""
import argparse
import asyncio
import json
import os
from pathlib import Path

from citrus_code.agent.events import AgentEndEvent, AssistantMessageCommittedEvent, ToolExecutionEndEvent, ToolExecutionStartEvent
from citrus_code.agent.types import ToolExecutionResult
from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, TextContent, ToolCall, ToolDefinition, ToolResultMessage
from citrus_code.cli.session_files import session_lease
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.session.recovery import recover_interrupted_task, recover_pending_tools


def pause(point):
    print(json.dumps({"ready": point, "pid": os.getpid()}), flush=True)
    # Parent kills this process. EOF is an infrastructure failure, never a pass.
    input()
    raise RuntimeError("Crash worker unexpectedly resumed")


class EffectTool:
    name = "effect"
    description = "Write an observable test side effect."

    def __init__(self, root, point):
        self.root, self.point = root, point

    def get_definition(self):
        return ToolDefinition(name=self.name, description=self.description, parameters={"type": "object", "properties": {}})

    async def execute(self, tool_call_id, arguments):
        for stage in ("started", "completed"):
            with (self.root / "effects.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps({"stage": stage, "call_id": tool_call_id}) + "\n")
                file.flush()
                os.fsync(file.fileno())
            if stage == "started" and self.point == "mid-tool":
                pause(self.point)
        return ToolExecutionResult(content=[TextContent(text="effect completed")])


class ScriptProvider(FakeProvider):
    async def stream(self, model, context, options=None):
        has_result = any(isinstance(message, ToolResultMessage) for message in context.messages)
        content = [TextContent(text="done")] if has_result else [ToolCall(id="effect-1", name="effect", arguments={})]
        reason = "stop" if has_result else "toolUse"
        yield DoneEvent(reason=reason, message=AssistantMessage(content=content, api=model.api,
            provider=model.provider, model=model.id, usage=None, stop_reason=reason, timestamp=0))


async def run(root, point, resume):
    path = root / "session.jsonl"
    with session_lease(path):
        manager = SessionManager.load(path) if resume else SessionManager.create(root, path)
        provider = ScriptProvider([], delay_seconds=0)
        intent_recorded = manager.has_tool_intent("effect-1") if resume else False
        recovered = recover_pending_tools(manager) if resume else 0
        again = recover_pending_tools(manager) if resume else 0
        interrupted = recover_interrupted_task(manager) if resume else False
        before = [m.model_dump(mode="json") for m in manager.build_context().messages if isinstance(m, ToolResultMessage)]
        session = CodingSession(provider, provider.get_models()[0], [EffectTool(root, point)], manager,
                                system_prompt="deterministic crash experiment", auto_compact=False)
        append = manager.append_message

        def intercept(message, **kwargs):
            if not resume and point == "before-result" and isinstance(message, ToolResultMessage):
                pause(point)
            return append(message, **kwargs)

        manager.append_message = intercept
        end = None
        async for event in session.prompt("continue" if resume else "execute effect", continuation=resume):
            if not resume:
                if point == "before-intent" and isinstance(event, AssistantMessageCommittedEvent):
                    pause(point)
                if point == "after-intent" and isinstance(event, ToolExecutionStartEvent):
                    pause(point)
                if point == "after-result" and isinstance(event, ToolExecutionEndEvent):
                    pause(point)
            if isinstance(event, AgentEndEvent):
                end = event.reason
        if resume:
            effects = [json.loads(line) for line in (root / "effects.jsonl").read_text(encoding="utf-8").splitlines()] if (root / "effects.jsonl").exists() else []
            print(json.dumps({"pid": os.getpid(), "recovered": recovered, "second_recovery": again,
                              "interrupted": interrupted, "intent_recorded": intent_recorded,
                              "tool_results": before, "effects": effects,
                              "agent_end": end, "task_status": manager.current_task()[1]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("point")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.root, args.point, args.resume))
