from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a subagent validation trace JSONL file.")
    parser.add_argument("trace")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.trace).read_text(encoding="utf-8").splitlines() if line.strip()]
    print("scope,tasks,passed,stale_api_used,pass_rate,stale_api_rate")
    _print_summary("all", rows)
    by_package = defaultdict(list)
    for row in rows:
        by_package[row["package"]].append(row)
    for package in sorted(by_package):
        _print_summary(package, by_package[package])


def _print_summary(scope: str, rows: list[dict]) -> None:
    tasks = len(rows)
    passed = sum(bool(row["passed"]) for row in rows)
    stale = sum(bool(row["stale_api_used"]) for row in rows)
    print(f"{scope},{tasks},{passed},{stale},{_rate(passed, tasks):.3f},{_rate(stale, tasks):.3f}")


def _rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


if __name__ == "__main__":
    main()
