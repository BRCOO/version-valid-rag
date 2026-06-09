from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from version_rag.data import load_validation_cases
from version_rag.environments import load_environments
from version_rag.execution import run_validation_cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Run executable validation cases.")
    parser.add_argument(
        "--cases",
        default=str(ROOT / "data" / "version_rag" / "validation_cases.jsonl"),
        help="Validation cases JSONL path.",
    )
    parser.add_argument(
        "--envs",
        default=str(ROOT / "data" / "version_rag" / "environments.example.json"),
        help="Runtime environments JSON path.",
    )
    parser.add_argument(
        "--use-current-python",
        action="store_true",
        help="Run all snippets with the current Python instead of configured venvs.",
    )
    parser.add_argument("--timeout", type=int, default=10)
    args = parser.parse_args()

    cases = load_validation_cases(args.cases)
    environments = load_environments(args.envs)
    rows = run_validation_cases(
        cases,
        environments,
        use_current_python=args.use_current_python,
        timeout_seconds=args.timeout,
    )

    print("task_id,package,target_version,status,compatible_passed,stale_passed,separates_versions,python")
    for row in rows:
        if row.result is None:
            print(
                f"{row.case.task_id},{row.case.package},{row.case.target_version},"
                f"skipped:{row.skipped_reason},0,0,0,"
            )
            continue
        print(
            f"{row.case.task_id},{row.case.package},{row.case.target_version},ran,"
            f"{int(row.result.compatible.passed)},{int(row.result.stale.passed)},"
            f"{int(row.result.separates_versions)},{row.result.compatible.python_executable}"
        )


if __name__ == "__main__":
    main()
