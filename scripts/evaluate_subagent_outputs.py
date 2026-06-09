from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from version_rag.data import load_tasks
from version_rag.environments import find_environment, load_environments
from version_rag.generation import contains_forbidden_symbol
from version_rag.validator import validate_python_snippet


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate subagent-generated code snippets.")
    parser.add_argument("--outputs", required=True, help="JSON object mapping task_id to generated code.")
    parser.add_argument("--tasks", default=str(ROOT / "data" / "version_rag" / "tasks.jsonl"))
    parser.add_argument("--envs", default=str(ROOT / "data" / "version_rag" / "environments.local.json"))
    parser.add_argument("--trace", default=str(ROOT / "runs" / "version_rag" / "subagent_smoke_005_trace.jsonl"))
    parser.add_argument("--strategy", default="subagent-version-aware-rag")
    parser.add_argument("--timeout", type=int, default=10)
    args = parser.parse_args()

    tasks = {task.task_id: task for task in load_tasks(args.tasks)}
    environments = load_environments(args.envs)
    outputs = json.loads(Path(args.outputs).read_text(encoding="utf-8"))
    if not isinstance(outputs, dict):
        raise ValueError("Expected outputs to be a JSON object mapping task_id to code.")

    trace_path = Path(args.trace)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with trace_path.open("w", encoding="utf-8") as handle:
        for task_id, code in outputs.items():
            if task_id not in tasks:
                raise ValueError(f"Unknown task_id in outputs: {task_id}")
            if not isinstance(code, str):
                raise ValueError(f"Code for {task_id} must be a string.")
            task = tasks[task_id]
            environment = find_environment(environments, task.package, task.target_version)
            if environment is None:
                validation = None
                skipped_reason = "missing-environment"
            else:
                validation = validate_python_snippet(
                    code,
                    timeout_seconds=args.timeout,
                    python_executable=environment.python_executable,
                )
                skipped_reason = None
            stale = contains_forbidden_symbol(code, task)
            row = {
                "created_at": int(time.time()),
                "strategy": args.strategy,
                "task_id": task.task_id,
                "package": task.package,
                "target_version": task.target_version,
                "query": task.query,
                "expected_symbols": list(task.expected_symbols),
                "forbidden_symbols": list(task.forbidden_symbols),
                "code": code,
                "validation": None
                if validation is None
                else {
                    "passed": validation.passed,
                    "returncode": validation.returncode,
                    "stdout": validation.stdout,
                    "stderr": validation.stderr,
                    "python_executable": validation.python_executable,
                },
                "passed": bool(validation and validation.passed),
                "stale_api_used": stale,
                "skipped_reason": skipped_reason,
            }
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Trace: {trace_path}")
    print("strategy,task_id,package,target_version,status,passed,stale_api_used,returncode,skipped_reason")
    for row in rows:
        validation = row["validation"]
        print(
            f"{row['strategy']},{row['task_id']},{row['package']},{row['target_version']},"
            f"{'ran' if validation else 'skipped'},{int(row['passed'])},{int(row['stale_api_used'])},"
            f"{validation['returncode'] if validation else ''},{row['skipped_reason'] or ''}"
        )
    ran = [row for row in rows if row["validation"] is not None]
    pass_rate = _rate(sum(row["passed"] for row in ran), len(ran))
    stale_rate = _rate(sum(row["stale_api_used"] for row in ran), len(ran))
    print("\nSummary")
    print("strategy,tasks,ran,skipped,pass_rate,stale_api_rate")
    print(
        f"{args.strategy},{len(rows)},{len(ran)},{len(rows) - len(ran)},"
        f"{pass_rate:.3f},{stale_rate:.3f}"
    )


def _rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


if __name__ == "__main__":
    main()
