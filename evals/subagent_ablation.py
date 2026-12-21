"""Compare direct investigation with required parallel delegation on the same fixture."""
import asyncio
import json
import time
from pathlib import Path
from uuid import uuid4

from citrus_code.agent.events import AgentEndEvent, ToolExecutionEndEvent, TurnStartEvent
from citrus_code.ai.types import AssistantMessage, ModelOptions, TextContent
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.subagent import ExploreBatchTool
from citrus_code.coding.tools import ReadTool

ARMS = ("single", "delegated")
FILES = {"auth.py": 'AUTH_HEADER = "X-Nebula-Auth"\n', "retry.py": "MAX_ATTEMPTS = 4\n"}
PROMPT = ('调查 auth.py 的认证头名称及 retry.py 的最大尝试次数。必须读取文件核实；'
          '最终只输出 JSON，字段为 auth_header、retry_limit、sources（实际读取的文件名数组）。')


def grade_answer(answer):
    raw = answer.strip()
    if raw.startswith("```") and "\n" in raw:
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        data = json.loads(raw)
    except ValueError:
        return False
    return (isinstance(data, dict) and data.get("auth_header") == "X-Nebula-Auth"
            and type(data.get("retry_limit")) is int and data["retry_limit"] == 4
            and isinstance(data.get("sources"), list) and all(isinstance(item, str) for item in data["sources"])
            and sorted(data["sources"]) == sorted(FILES))


async def run_subagents(args, run_dir, budget, model, classify):
    results = []
    for arm in [name for name in ARMS if not args.case or name in args.case][:args.max_tasks]:
        if budget.calls >= budget.max_calls or budget.unknown_usage or budget.input_tokens + budget.output_tokens >= budget.max_tokens:
            results.append({"id": arm, "status": "not_run_budget"})
            continue
        root = run_dir / ("condition-" + uuid4().hex[:12])
        root.mkdir(parents=True)
        for name, content in FILES.items():
            (root / name).write_text(content, encoding="utf-8")
        manager = SessionManager.create(root, root / "session.jsonl")
        events, reads, active = [], set(), set()
        peak_children = 0
        def record(child, event):
            nonlocal peak_children
            if child and isinstance(event, TurnStartEvent):
                active.add(child)
                peak_children = max(peak_children, len(active))
            if child and isinstance(event, AgentEndEvent):
                active.discard(child)
            if isinstance(event, ToolExecutionEndEvent) and event.call.name == "read" and not event.result.message.is_error:
                name = event.call.arguments.get("path")
                if isinstance(name, str):
                    reads.add(Path(name).name)
            events.append({"child": child, "event": event.type, "time": time.monotonic()})
        async def child_event(child, event):
            record(child, event)
        policy = ("必须调用 explore_agents，将 auth.py 与 retry.py 分别分派给两个并行只读子智能体，提供明确文件路径，收到结果后汇总。"
                  if arm == "delegated" else "自行读取两个文件并汇总。")
        session = CodingSession(budget, model, [ReadTool(root)], manager, auto_compact=False,
            max_turns=args.max_calls, options=ModelOptions(max_output_tokens=args.max_output_tokens),
            system_prompt=f"你是只读代码调查助手，当前目录 {root}。" + policy)
        if arm == "delegated":
            session.replace_tools([ReadTool(root), ExploreBatchTool(session, root, on_event=child_event)])
        before = (budget.calls, budget.input_tokens, budget.output_tokens)
        starting_budget = {"remaining_calls": budget.max_calls - budget.calls,
                           "remaining_reported_tokens": budget.max_tokens - budget.input_tokens - budget.output_tokens}
        budget.peak_requests = 0
        started = time.monotonic()
        end = None
        async def run():
            nonlocal end
            async for event in session.prompt(PROMPT):
                record(None, event)
                if isinstance(event, AgentEndEvent):
                    end = event
        try:
            await asyncio.wait_for(run(), args.timeout)
            timed_out = False
        except asyncio.TimeoutError:
            timed_out = True
        answer = next(("\n".join(part.text for part in message.content if isinstance(part, TextContent))
                       for message in reversed(manager.build_context().messages) if isinstance(message, AssistantMessage)), "")
        child_files = list((root / "subagents").rglob("*.jsonl")) if (root / "subagents").exists() else []
        checks = {"answer_correct": grade_answer(answer), "files_read": reads == set(FILES),
                  "fixture_unchanged": all((root / name).read_text(encoding="utf-8") == text for name, text in FILES.items())}
        if arm == "delegated":
            checks["two_child_sessions"] = len(child_files) == 2
            checks["parallel_children"] = peak_children >= 2
            checks["parallel_model_requests"] = budget.peak_requests >= 2
            checks["children_completed"] = len(child_files) == 2 and all((SessionManager.load(path).current_task() or (None, None))[1] == "stop" for path in child_files)
        evidence = {"arm": arm, "prompt": PROMPT, "delegation_required": arm == "delegated", "answer": answer, "checks": checks,
                    "starting_budget": starting_budget,
                    "events": events, "peak_children": peak_children, "peak_model_requests": budget.peak_requests,
                    "child_sessions": [str(path.relative_to(run_dir)) for path in child_files]}
        (root / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        row = {"id": arm, "pair_id": "two-file-investigation-v1", "status": classify(end, budget.stopped, timed_out, all(checks.values())),
               "checks": checks, "duration_seconds": round(time.monotonic() - started, 3),
               "provider_calls": budget.calls - before[0], "input_tokens": budget.input_tokens - before[1],
               "output_tokens": budget.output_tokens - before[2], "usage_unknown": budget.unknown_usage,
               "starting_budget": starting_budget,
               "peak_children": peak_children, "peak_model_requests": budget.peak_requests,
               "evidence": f"{root.name}/evidence.json", "session": f"{root.name}/session.jsonl"}
        results.append(row)
        print(f"{arm}: {row['status']}")
    return results
