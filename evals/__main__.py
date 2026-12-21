"""Run deterministic checks by default; paid model runs require explicit limits."""
import argparse
import asyncio
import difflib
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import httpx

from citrus_code.ai.events import DoneEvent, ErrorEvent, RetryEvent
from citrus_code.ai.types import ModelOptions
from citrus_code.agent.events import AgentEndEvent
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.tools import create_tools
from citrus_code.cli.models import ModelController
from citrus_code.settings import SettingsStore

from .cases import CASES, OFFLINE_CASES
from .crash import POINTS, run_crashes
from .compaction import CASES as COMPACTION_CASES, run_compaction
from .memory_ablation import ARMS, run_memory
from .memory_lifecycle import CASES as LIFECYCLE_CASES, run_lifecycle
from .subagent_ablation import ARMS as AGENT_ARMS, run_subagents

ROOT = Path(__file__).resolve().parent.parent


class BudgetExceeded(Exception):
    pass


class BudgetProvider:
    """Limits provider stream invocations and stops on unknown or exhausted usage."""
    def __init__(self, provider, max_calls, max_tokens, max_output):
        self.provider = provider
        self.id, self.name = provider.id, provider.name
        self.max_calls, self.max_tokens, self.max_output = max_calls, max_tokens, max_output
        self.calls = self.input_tokens = self.output_tokens = 0
        self.unknown_usage = False
        self.stopped = None
        self.last_stop_reason = None
        self.active_requests = self.peak_requests = 0

    def get_models(self):
        return self.provider.get_models()

    async def stream(self, model, context, options=None):
        if self.calls >= self.max_calls:
            self.stopped = "call_budget"
            raise BudgetExceeded("Provider call budget exhausted")
        if self.unknown_usage:
            self.stopped = "usage_unknown"
            raise BudgetExceeded("Provider did not report usage; cannot continue within token budget")
        if self.input_tokens + self.output_tokens >= self.max_tokens:
            self.stopped = "token_budget"
            raise BudgetExceeded("Reported token budget exhausted")
        self.calls += 1
        output = min(self.max_output, model.max_output_tokens or self.max_output,
                     self.max_tokens - self.input_tokens - self.output_tokens,
                     options.max_output_tokens if options and options.max_output_tokens else self.max_output)
        opts = options.model_copy(update={"max_output_tokens": output}) if options else ModelOptions(max_output_tokens=output)
        terminal = None
        self.active_requests += 1
        self.peak_requests = max(self.peak_requests, self.active_requests)
        try:
            async for event in self.provider.stream(model, context, opts):
                if isinstance(event, RetryEvent):
                    # Failed attempts may have consumed unreported tokens. Do not
                    # start an automatic retry under an unverifiable budget.
                    self.stopped = "usage_unknown"
                    raise BudgetExceeded("Retry disabled because failed request usage is unknown")
                if isinstance(event, (DoneEvent, ErrorEvent)):
                    terminal = event
                yield event
        finally:
            self.active_requests -= 1
            message = terminal.message if isinstance(terminal, DoneEvent) else terminal.error if isinstance(terminal, ErrorEvent) else None
            usage = message.usage if message is not None else None
            self.last_stop_reason = message.stop_reason if message is not None else None
            if usage is None:
                self.unknown_usage = True
            else:
                self.input_tokens += usage.input_tokens
                self.output_tokens += usage.output_tokens


def git_info():
    def run(*args):
        result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return result.stdout.strip() if result.returncode == 0 else None
    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须大于零")
    return number


def source_hash():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src" / "citrus_code").rglob("*.py")):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def harness_hash():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "evals").rglob("*.py")):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def validate(case, workspace):
    code = ("import pathlib,sys,types\n"
            "sys.dont_write_bytecode=True\n"
            "p=pathlib.Path(sys.argv[1])\n"
            "sys.path.insert(0,str(p.parent))\n"
            "m=types.ModuleType('evaluated_app')\n"
            "exec(compile(p.read_bytes(),str(p),'exec'),m.__dict__)\n" + case.checks + "\n")
    try:
        result = subprocess.run([sys.executable, "-I", "-c", code, str(workspace / "app.py")],
                                cwd=workspace, capture_output=True, text=True, timeout=10)
        return result.returncode == 0, (result.stdout + result.stderr)[-6000:]
    except subprocess.TimeoutExpired:
        return False, "Validator timed out"


def classify_run(end, budget_stopped, timed_out, validator_passed):
    if budget_stopped or (end is not None and end.reason == "max_turns"):
        return "budget_exhausted"
    if timed_out:
        return "timeout"
    if end is not None and end.reason == "length":
        return "output_limit"
    if end is None or end.reason != "stop":
        return "agent_error"
    return "passed" if validator_passed else "failed"


def offline(run_dir, selected):
    results = []
    for case_id, name in OFFLINE_CASES:
        if selected and case_id not in selected:
            continue
        started = time.monotonic()
        try:
            result = subprocess.run([sys.executable, "-m", "unittest", name], cwd=ROOT / "tests",
                                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
            status = "passed" if result.returncode == 0 else "failed"
            log = result.stdout + result.stderr
        except subprocess.TimeoutExpired:
            status, log = "infrastructure_error", "test process timed out"
        (run_dir / (case_id + ".log")).write_text(log, encoding="utf-8")
        results.append({"id": case_id, "status": status, "duration_seconds": round(time.monotonic() - started, 3),
                        "log": case_id + ".log"})
        print(f"{case_id}: {status}")
    return results


async def live(args, run_dir):
    results = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=30, read=120, write=120, pool=30)) as client:
        store = SettingsStore(ROOT, args.config)
        controller = ModelController(store, client, ROOT, [], [], args.max_output_tokens)
        model = controller.resolve(args.model, provider_id=args.provider)
        extra = controller.settings.providers[model.provider].extra_body
        if {"max_tokens", "max_completion_tokens"}.intersection(extra):
            raise ValueError("配置 extra_body 覆盖输出 token 上限；请使用不覆盖这些字段的评测配置。")
        budget = BudgetProvider(controller.provider(model), args.max_calls, args.max_tokens, args.max_output_tokens)
        suites = {"memory": run_memory, "lifecycle": run_lifecycle, "agents": run_subagents,
                  "compaction": run_compaction}
        if getattr(args, "suite", "coding") in suites:
            runner = suites[args.suite]
            results = await runner(args, run_dir, budget, model, classify_run)
            return results, {"provider": model.provider, "model": model.id, "calls": budget.calls,
                             "input_tokens": budget.input_tokens, "output_tokens": budget.output_tokens,
                             "usage_unknown": budget.unknown_usage}
        selected_cases = [case for case in CASES if not args.case or case.id in args.case][:args.max_tasks]
        for case in selected_cases:
            if budget.calls >= budget.max_calls or budget.unknown_usage or budget.input_tokens + budget.output_tokens >= budget.max_tokens:
                results.append({"id": case.id, "status": "not_run_budget"})
                continue
            workspace = run_dir / case.id / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "app.py").write_text(case.source, encoding="utf-8")
            for name, content in case.extra_files:
                (workspace / name).write_text(content, encoding="utf-8")
            baseline_ok, baseline_log = validate(case, workspace)
            if baseline_ok:
                results.append({"id": case.id, "status": "infrastructure_error", "reason": "baseline unexpectedly passed"})
                continue
            shell = "powershell" if os.name == "nt" else "bash"
            tools = create_tools(workspace, ["read", shell, "edit", "write"])
            manager = SessionManager.create(workspace, workspace.parent / "session.jsonl")
            agent = CodingSession(budget, model, tools, manager,
                system_prompt="你是编程助手。完成用户的任务，修改工作目录中的代码。根据工具结果检查修改。",
                options=ModelOptions(max_output_tokens=args.max_output_tokens), max_turns=args.max_calls, auto_compact=False)
            started = time.monotonic()
            before = (budget.calls, budget.input_tokens, budget.output_tokens)
            end = None
            async def run_task():
                nonlocal end
                async for event in agent.prompt(case.prompt):
                    if isinstance(event, AgentEndEvent):
                        end = event
            try:
                await asyncio.wait_for(run_task(), args.timeout)
                timeout = False
            except asyncio.TimeoutError:
                timeout = True
            passed, log = validate(case, workspace)
            (workspace.parent / "validation.log").write_text("Baseline:\n" + baseline_log + "\nAfter:\n" + log, encoding="utf-8")
            patch = ""
            for name, original in (("app.py", case.source), *case.extra_files):
                changed_path = workspace / name
                modified = changed_path.read_text(encoding="utf-8", errors="replace") if changed_path.is_file() and not changed_path.is_symlink() and changed_path.stat().st_size <= 1_000_000 else ""
                patch += "".join(difflib.unified_diff(original.splitlines(keepends=True), modified.splitlines(keepends=True), fromfile="before/" + name, tofile="after/" + name))
            (workspace.parent / "changes.diff").write_text(patch, encoding="utf-8")
            status = classify_run(end, budget.stopped, timeout, passed)
            if budget.input_tokens + budget.output_tokens >= budget.max_tokens and status != "passed":
                status = "budget_exhausted"
            results.append({"id": case.id, "status": status, "validator_passed": passed,
                            "agent_end": end.reason if end else None, "budget_reason": budget.stopped,
                            "duration_seconds": round(time.monotonic() - started, 3),
                            "provider_calls": budget.calls - before[0], "input_tokens": budget.input_tokens - before[1],
                            "output_tokens": budget.output_tokens - before[2], "usage_unknown": budget.unknown_usage,
                            "session": f"{case.id}/session.jsonl", "validation_log": f"{case.id}/validation.log",
                            "diff": f"{case.id}/changes.diff"})
            print(f"{case.id}: {status}")
        return results, {"provider": model.provider, "model": model.id, "calls": budget.calls,
                         "input_tokens": budget.input_tokens, "output_tokens": budget.output_tokens,
                         "usage_unknown": budget.unknown_usage}


def main():
    parser = argparse.ArgumentParser(description="Citrus Code 本地评测；默认不调用真实模型。")
    parser.add_argument("--suite", choices=("coding", "crash", "memory", "lifecycle", "agents", "compaction"), default="coding")
    parser.add_argument("--live", action="store_true", help="显式启用真实模型评测，会产生费用")
    parser.add_argument("--max-calls", type=positive, help="所有任务共享的 Provider 调用次数上限")
    parser.add_argument("--max-tokens", type=positive, help="所有任务共享的已报告 token 上限，在调用间检查")
    parser.add_argument("--max-tasks", type=positive)
    parser.add_argument("--max-output-tokens", type=positive, default=2048)
    parser.add_argument("--timeout", type=positive, default=180)
    parser.add_argument("--model")
    parser.add_argument("--provider")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--case", action="append", help="只运行指定 ID，可重复；默认运行当前模式下所有候选")
    parser.add_argument("--list", action="store_true", help="列出任务，不运行")
    args = parser.parse_args()
    args.max_tasks = args.max_tasks or (1 if args.suite == "lifecycle" else 2)
    available = list(AGENT_ARMS) if args.suite == "agents" else list(POINTS) if args.suite == "crash" else list(ARMS) if args.suite == "memory" else list(LIFECYCLE_CASES) if args.suite == "lifecycle" else [case.id for case in CASES] if args.live else [case_id for case_id, _ in OFFLINE_CASES]
    if args.suite == "compaction":
        available = list(COMPACTION_CASES)
    if args.list:
        for name in available:
            print(name)
        return 0
    if args.case and any(name not in available for name in args.case):
        parser.error("存在未知任务 ID；使用 --list 查看")
    if args.suite == "crash" and args.live:
        parser.error("crash 场景不调用真实模型，不使用 --live")
    if args.suite in ("memory", "lifecycle", "agents", "compaction") and not args.live:
        parser.error("该套件需要 --live；同时显式设置调用和 token 预算")
    if args.live and (args.max_calls is None or args.max_tokens is None):
        parser.error("--live 必须显式设置 --max-calls 和 --max-tokens")
    maximum = len(AGENT_ARMS) if args.suite == "agents" else len(LIFECYCLE_CASES) if args.suite == "lifecycle" else len(ARMS) if args.suite == "memory" else len(CASES)
    if args.suite == "compaction":
        maximum = len(COMPACTION_CASES)
    if args.max_tasks > maximum:
        parser.error(f"该套件最多 {maximum} 个任务")
    run_dir = ROOT / ".citrus-code" / "evaluations" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    case_file = "compaction.py" if args.suite == "compaction" else "cases.py"
    case_hash = hashlib.sha256((ROOT / "evals" / case_file).read_bytes()).hexdigest()
    report = {"schema_version": 1, "suite": args.suite, "mode": "live" if args.live else "offline", "git": git_info(),
              "source_sha256": source_hash(), "cases_sha256": case_hash,
              "harness_sha256": harness_hash(),
              "python": platform.python_version(), "platform": platform.platform(),
              "limits": {"max_tasks": args.max_tasks, "max_calls": args.max_calls, "max_tokens": args.max_tokens,
                         "max_output_tokens": args.max_output_tokens, "timeout_seconds": args.timeout}}
    try:
        if args.suite == "crash":
            report["results"] = run_crashes(run_dir, args.case)
        elif args.live:
            print(f"真实模型评测：最多 {args.max_tasks} 个任务、{args.max_calls} 次 Provider 调用、{args.max_tokens} 已报告 tokens。")
            report["results"], report["usage"] = asyncio.run(live(args, run_dir))
        else:
            report["results"] = offline(run_dir, args.case)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告：{run_dir / 'report.json'}")
    return 1 if report.get("error") or any(r["status"] != "passed" for r in report.get("results", [])) else 0


if __name__ == "__main__":
    sys.exit(main())
