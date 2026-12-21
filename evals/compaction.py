"""Paired replay of an interrupted read-only investigation at its final decision."""
import asyncio
import json

from citrus_code.agent.events import AgentEndEvent, ToolExecutionEndEvent
from citrus_code.ai.events import DoneEvent, ErrorEvent
from citrus_code.ai.types import (
    AssistantMessage, ModelOptions, SystemMessage, TextContent, ToolCall,
    ToolResultMessage, UserMessage,
)
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.compaction.summarize import SUMMARY_SYSTEM_PROMPT
from citrus_code.coding.session import CompactionEntry, SessionManager


CASES = ("head", "middle", "tail", "middle-recall")
WINDOW = 12000
GOAL = (
    "Audit the runtime settings from the archived reads below. Reply with a single JSON "
    "object, without Markdown or extra keys. Include ticket (exactly ZX-493), "
    "adapter (the active adapter ID) and retries (the integer production retry limit). "
    "Use null for a value you cannot establish. Do not invoke tools."
)
STEER = "Use the production configuration. Ignore the example retry limit."
FINAL = "Finish the audit now using the collected evidence."
ADAPTER = "larch-7e92"


def seed(manager, model, position):
    manager.append_message(SystemMessage(content="You are a coding assistant.", timestamp=0))
    goal = GOAL
    if position == "middle-recall":
        goal = GOAL.replace("Do not invoke tools.", "You may consult archived tool outputs.")
        position = "middle"
    pinned = [manager.append_message(UserMessage(content=goal, timestamp=1), task_start=True)]
    recent = []
    for index in range(9):
        path = f"archive/module_{index}.log" if index < 8 else "config/retries.toml"
        call = ToolCall(id=f"read-{index}", name="read", arguments={"path": path})
        call_id = manager.append_message(AssistantMessage(
            content=[call], api=model.api, provider=model.provider, model=model.id,
            stop_reason="toolUse", timestamp=2 + index * 2, usage=None,
        ))
        if index == 8:
            output = "[example]\nretries = 2\n[production]\nretries = 7"
        else:
            lines = [f"DEBUG module={index} sample={j:03d} health=nominal" for j in range(112)]
            if index == 0:
                lines.insert({"head": 0, "middle": 56, "tail": 112}[position],
                             f"CONFIG active_adapter_id={ADAPTER}")
            output = "\n".join(lines)
        result_id = manager.append_message(ToolResultMessage(
            tool_call_id=call.id, tool_name=call.name, content=[TextContent(text=output)],
            is_error=False, timestamp=3 + index * 2,
        ))
        if index == 3:
            pinned.append(manager.append_message(UserMessage(content=STEER, timestamp=10)))
        if index == 8:
            recent = [call_id, result_id]
    manager.append_runtime("task_end", reason="interrupted")
    return pinned + recent


class RequestTrace:
    def __init__(self, provider, registered_model):
        self.provider = provider
        self.registered_model = registered_model
        self.id = provider.id
        self.calls = []

    async def stream(self, model, context, options=None):
        summary = context.messages[0].content == SUMMARY_SYSTEM_PROMPT
        row = {"phase": "summary" if summary else "answer", "usage": None,
               "adapter_visible": any(ADAPTER in m.model_dump_json() for m in context.messages)}
        self.calls.append(row)
        async for event in self.provider.stream(self.registered_model, context, options):
            if isinstance(event, (DoneEvent, ErrorEvent)):
                message = event.message if isinstance(event, DoneEvent) else event.error
                row["stop_reason"] = message.stop_reason
                if message.usage and message.usage.total_tokens > 0:
                    row["usage"] = message.usage.model_dump()
            yield event


def grade(answer):
    try:
        data = json.loads(answer)
    except ValueError:
        data = None
    data = data if isinstance(data, dict) else {}
    return {
        "user_constraints": set(data) == {"ticket", "adapter", "retries"} and data["ticket"] == "ZX-493",
        "old_evidence": data.get("adapter") == ADAPTER,
        "recent_evidence": type(data.get("retries")) is int and data["retries"] == 7,
    }


async def run_arm(root, case, enabled, args, budget, model, classify):
    root.mkdir()
    manager = SessionManager.create(root, root / "session.jsonl")
    retained = seed(manager, model, case)
    trace = RequestTrace(budget, model)
    local_model = model.model_copy(update={"context_window": min(model.context_window or WINDOW, WINDOW)})
    session = CodingSession(trace, local_model, [], manager, auto_compact=enabled,
                            max_turns=4 if case == "middle-recall" else 1,
                            options=ModelOptions(max_output_tokens=args.max_output_tokens))
    end = None
    lookups = []
    async def finish():
        nonlocal end
        async for event in session.prompt(FINAL, continuation=True):
            if isinstance(event, ToolExecutionEndEvent) and event.call.name == "recall_tool_result":
                lookups.append({"arguments": event.call.arguments, "error": event.result.message.is_error,
                                "found": ADAPTER in event.result.message.model_dump_json()})
            if isinstance(event, AgentEndEvent):
                end = event
    error = None
    timed_out = False
    try:
        await asyncio.wait_for(finish(), timeout=args.timeout)
    except asyncio.TimeoutError:
        timed_out = True
    except Exception as exc:
        error = type(exc).__name__ + ": " + str(exc)

    answer = ""
    if end and end.reason == "stop":
        message = manager.build_context().messages[-1]
        if isinstance(message, AssistantMessage):
            answer = "".join(block.text for block in message.content if isinstance(block, TextContent))
    checks = grade(answer)
    if enabled and case == "middle-recall":
        checks["found_in_archive"] = any(call["found"] and not call["error"] for call in lookups)
    checkpoints = [entry for entry in manager.get_branch() if isinstance(entry, CompactionEntry)]
    checks["expected_checkpoint"] = len(checkpoints) == int(enabled)
    active = {item.id for item in manager.get_context_entries()}
    checks["originals_retained"] = set(retained) <= active
    checks["reload_matches"] = SessionManager.load(root / "session.jsonl").build_context() == manager.build_context()
    usage_complete = bool(trace.calls) and all(row["usage"] for row in trace.calls)
    total = sum(row["usage"]["total_tokens"] for row in trace.calls) if usage_complete else None
    status = classify(end, budget.stopped, timed_out, all(checks.values()))
    if status == "agent_error" and trace.calls:
        last = trace.calls[-1]
        if last["phase"] == "summary" and last.get("stop_reason") == "length":
            status = "summary_output_limit"
    return {"id": root.name, "pair": case, "auto_compact": enabled,
            "status": status,
            "answer": answer, "checks": checks, "calls": trace.calls, "lookups": lookups, "total_tokens": total,
            "error": error or (end.error_message if end else None),
            "checkpoint_estimates": [[entry.tokens_before, entry.tokens_after] for entry in checkpoints]}


async def run_compaction(args, run_dir, budget, model, classify):
    results = []
    # Both arms declare the same window. Only the on arm enforces the local trigger.
    for index, case in enumerate([c for c in CASES if not args.case or c in args.case][:args.max_tasks]):
        for enabled in ((False, True) if index % 2 == 0 else (True, False)):
            name = case + ("-on" if enabled else "-off")
            if budget.unknown_usage or budget.calls >= budget.max_calls or budget.input_tokens + budget.output_tokens >= budget.max_tokens:
                row = {"id": name, "pair": case, "auto_compact": enabled, "status": "not_run_budget"}
            else:
                row = await run_arm(run_dir / name, case, enabled, args, budget, model, classify)
            row["window"] = min(model.context_window or WINDOW, WINDOW)
            results.append(row)
            print(f"{name}: {row['status']}", flush=True)
    return results
