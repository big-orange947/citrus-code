"""Kill a real process after a handshake, then verify recovery in another process."""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

POINTS = ("before-intent", "after-intent", "mid-tool", "before-result", "after-result")
ROOT = Path(__file__).resolve().parent.parent


def crash_case(run_dir, point):
    root = run_dir / point
    root.mkdir(parents=True)
    started = time.monotonic()
    command = [sys.executable, "-m", "evals.crash_worker", str(root), point]
    log = root / "worker.log"
    with log.open("w", encoding="utf-8") as errors:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=errors, text=True, encoding="utf-8")
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                ready = json.loads(executor.submit(child.stdout.readline).result(timeout=15))
                if ready.get("ready") != point:
                    raise RuntimeError("Worker did not reach the selected fault point")
                child.kill()
                exit_code = child.wait(timeout=10)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=10)
                child.stdin.close()
                child.stdout.close()
    result = subprocess.run(command + ["--resume"], cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", timeout=20)
    (root / "resume.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError("Resume worker failed; inspect resume.log")
    evidence = json.loads(result.stdout.strip().splitlines()[-1])
    expected_stages = {"before-intent": [], "after-intent": [], "mid-tool": ["started"],
                       "before-result": ["started", "completed"], "after-result": ["started", "completed"]}[point]
    tool = evidence["tool_results"][0]
    checks = {"killed": exit_code != 0, "different_process": ready["pid"] != evidence["pid"],
              "persisted_intent": evidence["intent_recorded"] == (point != "before-intent"),
              "no_repeated_side_effect": [entry["stage"] for entry in evidence["effects"]] == expected_stages,
              "recovery_idempotent": evidence["second_recovery"] == 0,
              "recovery_count": evidence["recovered"] == (0 if point == "after-result" else 1),
              "continued": evidence["agent_end"] == "stop" and evidence["task_status"] == "stop",
              "tool_state": (not tool["is_error"] if point == "after-result" else
                             ("not executed" if point == "before-intent" else "unknown") in tool["content"][0]["text"])}
    evidence.update({"checks": checks, "killed_pid": ready["pid"], "killed_exit_code": exit_code})
    (root / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return {"id": point, "status": "passed" if all(checks.values()) else "failed",
            "duration_seconds": round(time.monotonic() - started, 3), "evidence": f"{point}/evidence.json"}


def run_crashes(run_dir, selected=None):
    results = []
    for point in POINTS:
        if selected and point not in selected:
            continue
        try:
            row = crash_case(run_dir, point)
        except Exception as exc:
            row = {"id": point, "status": "infrastructure_error", "error": f"{type(exc).__name__}: {exc}"}
        results.append(row)
        print(f"{point}: {row['status']}")
    return results
