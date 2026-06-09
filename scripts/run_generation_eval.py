from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from version_rag.data import load_chunks, load_tasks, load_validation_cases
from version_rag.environments import load_environments
from version_rag.generation import evaluate_generation_strategies, summarize_generation
from version_rag.retriever import LexicalRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mock generation evaluation for Experiment 002.")
    parser.add_argument(
        "--tasks",
        default=str(ROOT / "data" / "version_rag" / "tasks.jsonl"),
        help="Version-sensitive task JSONL path.",
    )
    parser.add_argument(
        "--chunks",
        default=str(ROOT / "data" / "version_rag" / "evidence_chunks.jsonl"),
        help="Evidence chunk JSONL path.",
    )
    parser.add_argument(
        "--cases",
        default=str(ROOT / "data" / "version_rag" / "validation_cases.real.jsonl"),
        help="Validation case JSONL path.",
    )
    parser.add_argument(
        "--envs",
        default=str(ROOT / "data" / "version_rag" / "environments.local.json"),
        help="Runtime environments JSON path.",
    )
    parser.add_argument(
        "--use-current-python",
        action="store_true",
        help="Run snippets with the current Python instead of configured venvs.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=10)
    args = parser.parse_args()

    tasks = load_tasks(args.tasks)
    chunks = load_chunks(args.chunks)
    cases = load_validation_cases(args.cases)
    environments = load_environments(args.envs)
    retriever = LexicalRetriever(chunks)

    rows = evaluate_generation_strategies(
        tasks=tasks,
        cases=cases,
        retriever=retriever,
        environments=environments,
        top_k=args.top_k,
        use_current_python=args.use_current_python,
        timeout_seconds=args.timeout,
    )

    print("Per-task generation results")
    print(
        "strategy,task_id,package,target_version,status,passed,stale_api_used,"
        "source,retrieved_chunks,topk_conflicts,topk_forbidden,repair_attempted,"
        "repair_success,returncode,skipped_reason"
    )
    for row in rows:
        candidate = row.candidate
        validation = row.validation
        retrieved = "|".join(candidate.retrieved_chunk_ids) if candidate else ""
        print(
            f"{row.strategy},{row.task.task_id},{row.task.package},{row.task.target_version},"
            f"{'ran' if validation else 'skipped'},{int(row.passed)},{int(row.stale_api_used)},"
            f"{candidate.source if candidate else ''},{retrieved},"
            f"{candidate.topk_conflict_count if candidate else 0},"
            f"{int(candidate.topk_forbidden_symbol_hit) if candidate else 0},"
            f"{int(row.repair_attempted)},{int(row.repair_success)},"
            f"{validation.returncode if validation else ''},{row.skipped_reason or ''}"
        )

    print("\nSummary")
    print(
        "strategy,tasks,ran,skipped,pass_rate,stale_api_rate,topk_forbidden_rate,"
        "repair_attempt_rate,repair_success_rate"
    )
    for summary in summarize_generation(rows):
        print(
            f"{summary.strategy},{summary.task_count},{summary.ran_count},{summary.skipped_count},"
            f"{summary.pass_rate:.3f},{summary.stale_api_rate:.3f},"
            f"{summary.topk_forbidden_rate:.3f},{summary.repair_attempt_rate:.3f},"
            f"{summary.repair_success_rate:.3f}"
        )


if __name__ == "__main__":
    main()
