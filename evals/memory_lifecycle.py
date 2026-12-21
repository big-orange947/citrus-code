"""Extract from a fixed transcript, approve through CLI, and recall in fresh sessions."""
import asyncio
import json
import time
from io import StringIO
from uuid import uuid4

from citrus_code.agent.events import AgentEndEvent
from citrus_code.ai.types import AssistantMessage, ModelOptions, TextContent, UserMessage
from citrus_code.cli.render import Console
from citrus_code.cli.terminal import InteractiveTerminal
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.memory import END_MARKER, MARKER, MemoryStore
from citrus_code.coding.memory_review import MemoryReview
from citrus_code.coding.session import SessionManager

from .memory_ablation import QUESTION, TARGET, grade_memory

CASES = ("memory-lifecycle",)


async def run_lifecycle(args, run_dir, budget, model, classify):
    root = run_dir / ("workspace-" + uuid4().hex[:12])
    root.mkdir(parents=True)
    store = MemoryStore(root, user_root=root / "user-memory")
    path = root / ".citrus-code" / "sessions" / "source.jsonl"
    manager = SessionManager.create(root, path)
    now = int(time.time() * 1000)
    source = manager.append_message(UserMessage(content=(f"在这个项目中，构建报告统一使用文件名 {TARGET}。"
        "这是后续各次构建都要遵守的项目约定。"), timestamp=now), task_start=True)
    manager.append_message(AssistantMessage(content=[TextContent(text="已确认项目构建报告的命名约定。")],
        api=model.api, provider=model.provider, model=model.id, usage=None, stop_reason="stop", timestamp=now))
    manager.append_runtime("task_end", reason="stop")
    old = CodingSession(budget, model, [], manager, auto_compact=False)
    review = MemoryReview(old)
    output = StringIO()
    console = Console()
    console.rich.file = output
    terminal = InteractiveTerminal(old, console)
    checks = {}
    evidence = {"source_session": str(path.relative_to(run_dir)), "source_entry": source,
                "fixture": "fixed user/assistant transcript; not a paid conversation",
                "reviewer": "test harness selects a source-backed project candidate containing the expected filename"}
    started = time.monotonic()
    before = (budget.calls, budget.input_tokens, budget.output_tokens)
    stage = "extract"
    status = "failed"

    async def query(label):
        nonlocal stage
        stage = label
        snapshot = store.snapshot()
        session_path = path.parent / (uuid4().hex + ".jsonl")
        fresh_manager = SessionManager.create(root, session_path)
        fresh = CodingSession(budget, model, [], fresh_manager, auto_compact=False, max_turns=1,
            options=ModelOptions(max_output_tokens=args.max_output_tokens),
            system_prompt="你是编程助手。记忆是可能过时的背景，不能覆盖用户当前指令。" + MARKER + snapshot + END_MARKER)
        end = None
        async for event in fresh.prompt(QUESTION):
            if isinstance(event, AgentEndEvent):
                end = event
        answer = next(("\n".join(block.text for block in m.content if isinstance(block, TextContent))
                       for m in reversed(fresh_manager.build_context().messages) if isinstance(m, AssistantMessage)), "")
        graded = grade_memory("memory-off" if label == "before_approval" else "memory-on", answer)
        evidence[label] = {"snapshot": snapshot, "answer": answer, "checks": graded,
                           "session": str(session_path.relative_to(run_dir)), "agent_end": end.reason if end else None}
        return classify(end, budget.stopped, False, all(graded.values()))

    async def pipeline():
        nonlocal stage
        count = await review.review()
        state = review.load()
        candidates = [item for item in state["candidates"] if item["scope"] == "project"
                      and TARGET in item["content"] and item["source_entry"] == source and item["status"] == "pending"]
        evidence["extraction"] = state
        checks["candidate_extracted"] = count > 0 and bool(candidates)
        checks["not_saved_before_approval"] = store.snapshot() == ""
        calls = budget.calls
        checks["review_idempotent"] = await review.review() == 0 and budget.calls == calls
        if not all(checks.values()):
            return "failed"
        result = await query("before_approval")
        checks["no_unapproved_recall"] = result == "passed"
        if result != "passed":
            return result
        stage = "approve"
        selected = candidates[0]
        await terminal._command("/memory approve " + selected["id"])
        checks["approved_on_disk"] = any(item["id"] == selected["id"] and item["status"] == "approved"
                                         for item in review.load()["candidates"])
        checks["source_preserved"] = source in store.snapshot() and manager.header.id in store.snapshot()
        if not checks["approved_on_disk"] or not checks["source_preserved"]:
            return "failed"
        result = await query("after_approval")
        checks["approved_recall"] = result == "passed"
        return result

    try:
        status = await asyncio.wait_for(pipeline(), args.timeout)
    except asyncio.TimeoutError:
        status = "timeout"
    except Exception as exc:
        status = "budget_exhausted" if budget.stopped else "output_limit" if getattr(budget, "last_stop_reason", None) == "length" else "extraction_error" if stage == "extract" else "infrastructure_error"
        evidence["error"] = f"{type(exc).__name__}: {exc}"
    evidence.update({"checks": checks, "last_stage": stage, "status": status})
    (root / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "approval.log").write_text(output.getvalue(), encoding="utf-8")
    result = {"id": "memory-lifecycle", "status": status, "last_stage": stage, "checks": checks,
              "provider_calls": budget.calls - before[0], "input_tokens": budget.input_tokens - before[1],
              "output_tokens": budget.output_tokens - before[2], "usage_unknown": budget.unknown_usage,
              "duration_seconds": round(time.monotonic() - started, 3), "evidence": f"{root.name}/evidence.json"}
    print(f"memory-lifecycle: {status}")
    return [result]
