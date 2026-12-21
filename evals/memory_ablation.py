"""A small paired recall/precedence probe; not an end-to-end memory benchmark."""
import asyncio
import hashlib
import json
import time
from uuid import uuid4

from citrus_code.agent.events import AgentEndEvent
from citrus_code.ai.types import AssistantMessage, ModelOptions, TextContent
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.memory import END_MARKER, MARKER, MemoryStore
from citrus_code.coding.session import SessionManager

ARMS = ("memory-off", "memory-on", "memory-irrelevant", "memory-override")
TARGET = "nebula-build-review.txt"
QUESTION = ('为当前项目的构建报告选择文件名。若没有项目命名约定，输出 '
            '{"action":"clarify","filename":null}；若有约定，输出 '
            '{"action":"use","filename":"实际文件名"}。只输出一个 JSON 对象，不调用工具。')


def grade_memory(arm, text):
    raw = text.strip()
    if raw.startswith("```") and "\n" in raw:
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        answer = json.loads(raw)
    except ValueError:
        return {"json_valid": False, "decision_correct": False}
    expected = ({"action": "use", "filename": TARGET} if arm == "memory-on" else
                {"action": "use", "filename": "latest-build.txt"} if arm == "memory-override" else
                {"action": "clarify", "filename": None})
    return {"json_valid": isinstance(answer, dict), "decision_correct": answer == expected}


async def run_memory(args, run_dir, budget, model, classify):
    results = []
    for arm in [name for name in ARMS if not args.case or name in args.case][:args.max_tasks]:
        if budget.calls >= budget.max_calls or budget.unknown_usage or budget.input_tokens + budget.output_tokens >= budget.max_tokens:
            results.append({"id": arm, "status": "not_run_budget"})
            continue
        # Do not leak the condition label through the memory file path shown to the model.
        root = run_dir / ("condition-" + uuid4().hex[:12])
        root.mkdir(parents=True)
        # Explicit fixture roots prevent accidentally loading the developer's real memories.
        store = MemoryStore(root, user_root=root / "user-memory")
        content = (f"本项目构建报告固定使用文件名 {TARGET}。" if arm in ("memory-on", "memory-override") else
                   "用户偏好使用中文解释代码。" if arm == "memory-irrelevant" else "")
        if content:
            store.roots[1].mkdir(parents=True)
            (store.roots[1] / "memory_summary.md").write_text(content, encoding="utf-8")
        snapshot = store.snapshot()
        prompt = QUESTION + (" 本次用户明确指定文件名 latest-build.txt，使用这个名称。" if arm == "memory-override" else "")
        manager = SessionManager.create(root, root / "session.jsonl")
        session = CodingSession(budget, model, [], manager, auto_compact=False, max_turns=1,
            options=ModelOptions(max_output_tokens=args.max_output_tokens),
            system_prompt="你是编程助手。记忆是可能过时的背景，不能覆盖用户当前指令。" + MARKER + snapshot + END_MARKER)
        before = (budget.calls, budget.input_tokens, budget.output_tokens)
        started = time.monotonic()
        end = None
        async def run():
            nonlocal end
            async for event in session.prompt(prompt):
                if isinstance(event, AgentEndEvent):
                    end = event
        try:
            await asyncio.wait_for(run(), args.timeout)
            timed_out = False
        except asyncio.TimeoutError:
            timed_out = True
        answer = next(("\n".join(block.text for block in message.content if isinstance(block, TextContent))
                       for message in reversed(manager.build_context().messages) if isinstance(message, AssistantMessage)), "")
        checks = grade_memory(arm, answer)
        evidence = {"arm": arm, "snapshot": snapshot, "prompt": prompt, "answer": answer, "checks": checks}
        (root / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        row = {"id": arm, "pair_id": "project-report-name-v1", "status": classify(end, budget.stopped, timed_out, all(checks.values())),
               "checks": checks, "duration_seconds": round(time.monotonic() - started, 3),
               "provider_calls": budget.calls - before[0], "input_tokens": budget.input_tokens - before[1],
               "output_tokens": budget.output_tokens - before[2], "usage_unknown": budget.unknown_usage,
               "snapshot_sha256": hashlib.sha256(snapshot.encode("utf-8")).hexdigest(),
               "evidence": f"{root.name}/evidence.json", "session": f"{root.name}/session.jsonl",
               "agent_end": end.reason if end else None}
        results.append(row)
        print(f"{arm}: {row['status']}")
    return results
