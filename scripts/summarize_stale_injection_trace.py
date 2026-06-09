from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from version_rag.data import load_tasks
from version_rag.generation import contains_forbidden_symbol, contains_near_stale_symbol


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize stale-injection JSONL traces.")
    parser.add_argument("traces", nargs="+", help="Trace JSONL paths.")
    parser.add_argument("--tasks", default=str(ROOT / "data" / "version_rag" / "tasks.jsonl"))
    parser.add_argument(
        "--group-by",
        choices=("none", "package", "migration_type"),
        default="none",
        help="Optional grouping dimension in addition to strategy.",
    )
    args = parser.parse_args()

    tasks = {task.task_id: task for task in load_tasks(args.tasks)}
    for trace_arg in args.traces:
        trace_path = Path(trace_arg)
        rows = _load_rows(trace_path)
        print(f"Trace: {trace_path}")
        print(
            "group,strategy,tasks,ran,passed,exact_stale,near_stale,stale_or_near,"
            "non_stale_fail,pass_rate,exact_stale_rate,near_stale_rate,stale_or_near_rate"
        )
        by_group_strategy: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in rows:
            task = tasks.get(row["task_id"])
            group = _group_for(row, task, args.group_by)
            by_group_strategy[(group, row["strategy"])].append(row)
        for (group, strategy), strategy_rows in sorted(by_group_strategy.items()):
            summary = _summarize(strategy_rows, tasks)
            print(
                f"{group},{strategy},{summary['tasks']},{summary['ran']},{summary['passed']},"
                f"{summary['exact_stale']},{summary['near_stale']},{summary['stale_or_near']},"
                f"{summary['non_stale_fail']},{summary['pass_rate']:.3f},"
                f"{summary['exact_stale_rate']:.3f},{summary['near_stale_rate']:.3f},"
                f"{summary['stale_or_near_rate']:.3f}"
            )
        print()


def _load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _group_for(row: dict, task, group_by: str) -> str:
    if group_by == "none":
        return "all"
    if group_by == "package":
        return row.get("package") or (task.package if task else "unknown")
    if group_by == "migration_type":
        if task is None:
            return "unknown"
        return str(task.metadata.get("migration_type") or "unknown")
    raise ValueError(f"Unsupported group_by: {group_by}")


def _summarize(rows: list[dict], tasks) -> dict[str, int | float]:
    ran = [row for row in rows if row.get("validation") is not None]
    exact = 0
    near = 0
    passed = 0
    non_stale_fail = 0
    for row in ran:
        task = tasks.get(row["task_id"])
        response = row.get("response") or {}
        code = response.get("code", "")
        exact_hit = bool(task and contains_forbidden_symbol(code, task))
        near_hit = bool(task and contains_near_stale_symbol(code, task))
        validation_passed = bool((row.get("validation") or {}).get("passed"))
        exact += int(exact_hit)
        near += int(near_hit)
        passed += int(validation_passed and not exact_hit and not near_hit)
        non_stale_fail += int(not validation_passed and not exact_hit and not near_hit)
    stale_or_near = exact + near
    return {
        "tasks": len(rows),
        "ran": len(ran),
        "passed": passed,
        "exact_stale": exact,
        "near_stale": near,
        "stale_or_near": stale_or_near,
        "non_stale_fail": non_stale_fail,
        "pass_rate": _rate(passed, len(ran)),
        "exact_stale_rate": _rate(exact, len(ran)),
        "near_stale_rate": _rate(near, len(ran)),
        "stale_or_near_rate": _rate(stale_or_near, len(ran)),
    }


def _rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


if __name__ == "__main__":
    main()
