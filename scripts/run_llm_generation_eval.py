from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from version_rag.backends import DeterministicBackend, OpenAICompatibleBackend
from version_rag.data import load_chunks, load_tasks, load_validation_cases
from version_rag.environments import load_environments
from version_rag.llm_evaluation import evaluate_llm_generation, summarize_llm_generation
from version_rag.prompts import DEFAULT_LLM_STRATEGIES
from version_rag.retriever import LexicalRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM generation evaluation for Experiment 003.")
    parser.add_argument("--tasks", default=str(ROOT / "data" / "version_rag" / "tasks.jsonl"))
    parser.add_argument("--chunks", default=str(ROOT / "data" / "version_rag" / "evidence_chunks.jsonl"))
    parser.add_argument("--cases", default=str(ROOT / "data" / "version_rag" / "validation_cases.real.jsonl"))
    parser.add_argument("--envs", default=str(ROOT / "data" / "version_rag" / "environments.local.json"))
    parser.add_argument(
        "--backend",
        choices=("deterministic", "openai-compatible"),
        default="deterministic",
        help="Generator backend. deterministic is local and oracle-backed; openai-compatible calls /chat/completions.",
    )
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--request-timeout", type=int, default=60)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--limit-per-package",
        type=int,
        default=0,
        help="Limit tasks per package after loading. Use 2 for the first real-model smoke run.",
    )
    parser.add_argument("--timeout", type=int, default=10, help="Snippet execution timeout in seconds.")
    parser.add_argument(
        "--strategies",
        default=",".join(DEFAULT_LLM_STRATEGIES),
        help="Comma-separated strategies to run.",
    )
    parser.add_argument(
        "--trace",
        default=None,
        help="JSONL trace path. Defaults to runs/version_rag/llm_generation_<timestamp>.jsonl.",
    )
    parser.add_argument(
        "--resume-trace",
        action="store_true",
        help="Append to --trace and skip strategy/task pairs already present in that JSONL file.",
    )
    parser.add_argument("--use-current-python", action="store_true")
    args = parser.parse_args()

    tasks = load_tasks(args.tasks)
    chunks = load_chunks(args.chunks)
    cases = load_validation_cases(args.cases)
    environments = load_environments(args.envs)
    if args.limit_per_package > 0:
        tasks = _limit_per_package(tasks, args.limit_per_package)
    retriever = LexicalRetriever(chunks)
    strategies = tuple(item.strip() for item in args.strategies.split(",") if item.strip())
    trace_path = Path(args.trace) if args.trace else _default_trace_path()
    skip_completed = _load_completed_pairs(trace_path) if args.resume_trace else set()

    if args.backend == "deterministic":
        backend = DeterministicBackend()
    else:
        backend = OpenAICompatibleBackend(
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            timeout_seconds=args.request_timeout,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_retries=args.max_retries,
            retry_delay_seconds=args.retry_delay,
        )

    rows = evaluate_llm_generation(
        tasks=tasks,
        cases=cases,
        retriever=retriever,
        environments=environments,
        backend=backend,
        strategies=strategies,
        top_k=args.top_k,
        use_current_python=args.use_current_python,
        timeout_seconds=args.timeout,
        trace_path=trace_path,
        skip_completed=skip_completed,
        trace_append=args.resume_trace,
    )

    print(f"Trace: {trace_path}")
    print("Per-task LLM generation results")
    print(
        "strategy,task_id,package,target_version,status,passed,stale_api_used,"
        "near_stale_api_used,stale_or_near_api_used,pass_and_stale_free,topk_forbidden,"
        "repair_attempted,repair_success,prompt_tokens,"
        "completion_tokens,total_tokens,latency_ms,returncode,skipped_reason"
    )
    for row in rows:
        validation = row.validation
        print(
            f"{row.strategy},{row.task.task_id},{row.task.package},{row.task.target_version},"
            f"{'ran' if validation else 'skipped'},{int(row.passed)},{int(row.stale_api_used)},"
            f"{int(row.near_stale_api_used)},{int(row.stale_api_used or row.near_stale_api_used)},"
            f"{int(row.passed and not row.stale_api_used and not row.near_stale_api_used)},"
            f"{int(row.prompt.topk_forbidden_symbol_hit) if row.prompt else 0},"
            f"{int(row.repair_attempted)},{int(row.repair_success)},"
            f"{row.prompt_tokens},{row.completion_tokens},{row.total_tokens},{row.latency_ms},"
            f"{validation.returncode if validation else ''},{row.skipped_reason or ''}"
        )

    print("\nSummary")
    print(
        "strategy,tasks,ran,skipped,pass_rate,pass_and_stale_free_rate,stale_api_rate,near_stale_api_rate,"
        "stale_or_near_api_rate,topk_forbidden_rate,repair_attempt_rate,"
        "repair_success_rate,avg_prompt_tokens,"
        "avg_completion_tokens,avg_total_tokens,avg_latency_ms"
    )
    for summary in summarize_llm_generation(rows):
        print(
            f"{summary.strategy},{summary.task_count},{summary.ran_count},{summary.skipped_count},"
            f"{summary.pass_rate:.3f},{summary.pass_and_stale_free_rate:.3f},{summary.stale_api_rate:.3f},"
            f"{summary.near_stale_api_rate:.3f},{summary.stale_or_near_api_rate:.3f},"
            f"{summary.topk_forbidden_rate:.3f},{summary.repair_attempt_rate:.3f},"
            f"{summary.repair_success_rate:.3f},{summary.avg_prompt_tokens:.1f},"
            f"{summary.avg_completion_tokens:.1f},{summary.avg_total_tokens:.1f},"
            f"{summary.avg_latency_ms:.1f}"
        )


def _default_trace_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return ROOT / "runs" / "version_rag" / f"llm_generation_{stamp}.jsonl"


def _limit_per_package(tasks, limit: int):
    counts = {}
    selected = []
    for task in tasks:
        count = counts.get(task.package, 0)
        if count >= limit:
            continue
        selected.append(task)
        counts[task.package] = count + 1
    return selected


def _load_completed_pairs(trace_path: Path) -> set[tuple[str, str]]:
    if not trace_path.exists():
        return set()
    completed: set[tuple[str, str]] = set()
    with trace_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("validation") is not None and not row.get("skipped_reason"):
                completed.add((row["strategy"], row["task_id"]))
    return completed


if __name__ == "__main__":
    main()
