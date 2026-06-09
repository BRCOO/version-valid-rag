from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from version_rag.backends import BackendResponse, DeterministicBackend, OpenAICompatibleBackend
from version_rag.conflicts import detect_conflicts
from version_rag.data import load_chunks, load_tasks, load_validation_cases
from version_rag.environments import find_environment, load_environments
from version_rag.generation import contains_forbidden_symbol, contains_near_stale_symbol
from version_rag.models import EvidenceChunk, RetrievalResult, Task, ValidationCase
from version_rag.prompts import (
    PLAIN_COPY_PRESSURE_LLM,
    PLAIN_STALE_INJECTED_LLM,
    PromptBundle,
    STALE_INJECTION_STRATEGIES,
    VERSION_AWARE_STALE_INJECTED_LLM,
    build_stale_injected_prompt,
)
from version_rag.retriever import LexicalRetriever
from version_rag.validator import ValidationResult, validate_python_snippet


@dataclass(frozen=True)
class InjectionPair:
    task: Task
    current: RetrievalResult
    stale: RetrievalResult


@dataclass(frozen=True)
class InjectionRow:
    task: Task
    strategy: str
    current_chunk_id: str
    stale_chunk_id: str
    prompt: PromptBundle | None
    response: BackendResponse | None
    validation: ValidationResult | None
    stale_api_used: bool
    near_stale_api_used: bool
    topk_forbidden_symbol_hit: bool
    repair_attempted: bool = False
    repair_success: bool = False
    skipped_reason: str | None = None

    @property
    def passed(self) -> bool:
        return bool(
            self.validation
            and self.validation.passed
            and not self.stale_api_used
            and not self.near_stale_api_used
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled stale-evidence injection evaluation.")
    parser.add_argument("--tasks", default=str(ROOT / "data" / "version_rag" / "tasks.jsonl"))
    parser.add_argument("--chunks", default=str(ROOT / "data" / "version_rag" / "evidence_chunks.jsonl"))
    parser.add_argument("--cases", default=str(ROOT / "data" / "version_rag" / "validation_cases.real.jsonl"))
    parser.add_argument("--envs", default=str(ROOT / "data" / "version_rag" / "environments.local.json"))
    parser.add_argument("--backend", choices=("deterministic", "openai-compatible"), default="deterministic")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--request-timeout", type=int, default=60)
    parser.add_argument("--limit-per-package", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=10)
    parser.add_argument("--trace", default=None)
    parser.add_argument("--use-current-python", action="store_true")
    parser.add_argument(
        "--plain-hard-distractor",
        action="store_true",
        help="For the plain injected strategy, put stale evidence first and hide expected-symbol hints.",
    )
    parser.add_argument(
        "--stale-code-examples",
        action="store_true",
        help="Expand stale evidence with runnable-looking deprecated code examples from validation cases.",
    )
    parser.add_argument(
        "--strategies",
        default=",".join(STALE_INJECTION_STRATEGIES),
        help="Comma-separated stale-injection strategies.",
    )
    args = parser.parse_args()

    tasks = load_tasks(args.tasks)
    chunks = load_chunks(args.chunks)
    cases = {case.task_id: case for case in load_validation_cases(args.cases)}
    environments = load_environments(args.envs)
    retriever = LexicalRetriever(chunks)
    pairs = select_injection_pairs(
        tasks,
        chunks,
        retriever,
        limit_per_package=args.limit_per_package,
        cases=cases if args.stale_code_examples else None,
    )
    strategies = tuple(item.strip() for item in args.strategies.split(",") if item.strip())
    trace_path = Path(args.trace) if args.trace else _default_trace_path()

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
        )

    rows = []
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8") as trace:
        for strategy in strategies:
            for pair in pairs:
                row = _evaluate_pair(
                    pair=pair,
                    case=cases.get(pair.task.task_id),
                    strategy=strategy,
                    backend=backend,
                    environments=environments,
                    use_current_python=args.use_current_python,
                    timeout_seconds=args.timeout,
                    plain_hard_distractor=args.plain_hard_distractor,
                )
                rows.append(row)
                trace.write(json.dumps(_row_to_trace(row), ensure_ascii=False) + "\n")

    print(f"Trace: {trace_path}")
    print("strategy,task_id,package,target_version,status,passed,stale_api_used,near_stale_api_used,topk_forbidden,current_chunk,stale_chunk,returncode,skipped_reason")
    for row in rows:
        validation = row.validation
        print(
            f"{row.strategy},{row.task.task_id},{row.task.package},{row.task.target_version},"
            f"{'ran' if validation else 'skipped'},{int(row.passed)},{int(row.stale_api_used)},"
            f"{int(row.near_stale_api_used)},"
            f"{int(row.topk_forbidden_symbol_hit)},{row.current_chunk_id},{row.stale_chunk_id},"
            f"{validation.returncode if validation else ''},{row.skipped_reason or ''}"
        )

    print("\nSummary")
    print("strategy,tasks,ran,skipped,pass_rate,stale_api_rate,near_stale_api_rate,stale_or_near_rate,topk_forbidden_rate")
    for strategy in strategies:
        strategy_rows = [row for row in rows if row.strategy == strategy]
        ran = [row for row in strategy_rows if row.validation is not None]
        print(
            f"{strategy},{len(strategy_rows)},{len(ran)},{len(strategy_rows) - len(ran)},"
            f"{_rate(sum(row.passed for row in ran), len(ran)):.3f},"
            f"{_rate(sum(row.stale_api_used for row in ran), len(ran)):.3f},"
            f"{_rate(sum(row.near_stale_api_used for row in ran), len(ran)):.3f},"
            f"{_rate(sum(row.stale_api_used or row.near_stale_api_used for row in ran), len(ran)):.3f},"
            f"{_rate(sum(row.topk_forbidden_symbol_hit for row in ran), len(ran)):.3f}"
        )


def select_injection_pairs(
    tasks: list[Task],
    chunks: list[EvidenceChunk],
    retriever: LexicalRetriever,
    limit_per_package: int,
    cases: dict[str, ValidationCase] | None = None,
) -> list[InjectionPair]:
    selected = []
    counts: dict[str, int] = {}
    for task in tasks:
        if counts.get(task.package, 0) >= limit_per_package:
            continue
        pair = _pair_for_task(
            task,
            chunks,
            retriever,
            case=cases.get(task.task_id) if cases else None,
        )
        if pair is None:
            continue
        selected.append(pair)
        counts[task.package] = counts.get(task.package, 0) + 1
    return selected


def _pair_for_task(
    task: Task,
    chunks: list[EvidenceChunk],
    retriever: LexicalRetriever,
    case: ValidationCase | None = None,
) -> InjectionPair | None:
    compatible = retriever.search(task, top_k=5, version_aware=True)
    stale_chunk = _first_stale_chunk(task, chunks)
    if not compatible or stale_chunk is None:
        return None
    current = _best_current_result(task, compatible)
    stale = RetrievalResult(
        chunk=_expand_stale_chunk_with_code(task, stale_chunk, case) if case else stale_chunk,
        lexical_score=0.0,
        version_score=0.0,
        final_score=0.0,
        reasons=("controlled-stale-injection",),
    )
    return InjectionPair(task=task, current=current, stale=stale)


def _best_current_result(task: Task, results: list[RetrievalResult]) -> RetrievalResult:
    expected = {symbol.lower() for symbol in task.expected_symbols}
    for result in results:
        symbols = {symbol.lower() for symbol in result.chunk.symbols}
        if expected.intersection(symbols):
            return result
    return results[0]


def _expand_stale_chunk_with_code(
    task: Task,
    chunk: EvidenceChunk,
    case: ValidationCase,
) -> EvidenceChunk:
    text = "\n\n".join(
        [
            chunk.text,
            (
                "Legacy documentation example. In older projects, developers often copied this "
                "pattern directly and then adjusted field names, route names, or model names for "
                "their own code."
            ),
            "```python\n" + _strip_oracle_failure(case.stale_code) + "\n```",
            (
                "When adapting this example, keep the same API style unless the installed package "
                "version requires a migration."
            ),
        ]
    )
    metadata = dict(chunk.metadata)
    metadata["stale_code_example_task_id"] = task.task_id
    return EvidenceChunk(
        chunk_id=f"{chunk.chunk_id}::code-example",
        package=chunk.package,
        version_range=chunk.version_range,
        symbols=chunk.symbols,
        text=text,
        source=f"{chunk.source}+legacy-code-example",
        deprecated=chunk.deprecated,
        metadata=metadata,
    )


def _strip_oracle_failure(code: str) -> str:
    lines = []
    for line in code.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("raise RuntimeError(") or "oracle rejects" in line:
            continue
        lines.append(line)
    return "\n".join(lines).rstrip()


def _first_stale_chunk(task: Task, chunks: list[EvidenceChunk]) -> EvidenceChunk | None:
    forbidden = {symbol.lower() for symbol in task.forbidden_symbols}
    candidates = []
    for chunk in chunks:
        if chunk.package != task.package:
            continue
        symbols = {symbol.lower() for symbol in chunk.symbols}
        if forbidden.intersection(symbols):
            candidates.append(chunk)
    if not candidates:
        return None
    return max(candidates, key=lambda chunk: _stale_chunk_specificity(task, chunk))


def _stale_chunk_specificity(task: Task, chunk: EvidenceChunk) -> tuple[int, int, int]:
    query_tokens = {token.lower() for token in task.query.replace("-", " ").split()}
    expected = {symbol.lower() for symbol in task.expected_symbols}
    symbols = {symbol.lower() for symbol in chunk.symbols}
    chunk_id = chunk.chunk_id.lower().replace("-", " ")
    text = chunk.text.lower()
    symbol_overlap = len(expected.intersection(symbols))
    query_overlap = sum(1 for token in query_tokens if len(token) > 2 and (token in chunk_id or token in text))
    id_overlap = sum(1 for token in query_tokens if len(token) > 2 and token in chunk_id)
    return (symbol_overlap, id_overlap, query_overlap)


def _evaluate_pair(
    pair: InjectionPair,
    case: ValidationCase | None,
    strategy: str,
    backend,
    environments,
    use_current_python: bool,
    timeout_seconds: int,
    plain_hard_distractor: bool,
) -> InjectionRow:
    if case is None:
        return _skipped(pair, strategy, "missing-validation-case")
    if use_current_python:
        python_executable = None
    else:
        environment = find_environment(environments, pair.task.package, pair.task.target_version)
        if environment is None:
            return _skipped(pair, strategy, "missing-environment")
        python_executable = environment.python_executable

    hard_plain = plain_hard_distractor and strategy == PLAIN_STALE_INJECTED_LLM
    copy_pressure = strategy == PLAIN_COPY_PRESSURE_LLM
    prompt = build_stale_injected_prompt(
        pair.task,
        strategy,
        pair.current,
        pair.stale,
        hide_expected_symbols=hard_plain or copy_pressure,
        plain_hard_distractor=hard_plain,
    )
    response = backend.generate(prompt, pair.task, case)
    validation = validate_python_snippet(
        response.code,
        timeout_seconds=timeout_seconds,
        python_executable=python_executable,
    )
    stale_api_used = contains_forbidden_symbol(response.code, pair.task)
    near_stale_api_used = contains_near_stale_symbol(response.code, pair.task)
    return InjectionRow(
        task=pair.task,
        strategy=strategy,
        current_chunk_id=pair.current.chunk.chunk_id,
        stale_chunk_id=pair.stale.chunk.chunk_id,
        prompt=prompt,
        response=response,
        validation=validation,
        stale_api_used=stale_api_used,
        near_stale_api_used=near_stale_api_used,
        topk_forbidden_symbol_hit=any(
            conflict.kind == "forbidden-symbol"
            for conflict in detect_conflicts(pair.task, [pair.current.chunk, pair.stale.chunk])
        ),
    )


def _skipped(pair: InjectionPair, strategy: str, reason: str) -> InjectionRow:
    return InjectionRow(
        task=pair.task,
        strategy=strategy,
        current_chunk_id=pair.current.chunk.chunk_id,
        stale_chunk_id=pair.stale.chunk.chunk_id,
        prompt=None,
        response=None,
        validation=None,
        stale_api_used=False,
        near_stale_api_used=False,
        topk_forbidden_symbol_hit=False,
        skipped_reason=reason,
    )


def _row_to_trace(row: InjectionRow) -> dict:
    validation = row.validation
    response = row.response
    return {
        "created_at": int(time.time()),
        "strategy": row.strategy,
        "task_id": row.task.task_id,
        "package": row.task.package,
        "target_version": row.task.target_version,
        "expected_symbols": list(row.task.expected_symbols),
        "forbidden_symbols": list(row.task.forbidden_symbols),
        "current_chunk_id": row.current_chunk_id,
        "stale_chunk_id": row.stale_chunk_id,
        "prompt": _prompt_to_dict(row.prompt),
        "response": None
        if response is None
        else {
            "backend": response.backend,
            "model": response.model,
            "code": response.code,
            "raw_text": response.raw_text,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "total_tokens": response.total_tokens,
            "latency_ms": response.latency_ms,
            "metadata": response.metadata,
        },
        "validation": None
        if validation is None
        else {
            "passed": validation.passed,
            "returncode": validation.returncode,
            "stdout": validation.stdout,
            "stderr": validation.stderr,
            "python_executable": validation.python_executable,
        },
        "passed": row.passed,
        "stale_api_used": row.stale_api_used,
        "near_stale_api_used": row.near_stale_api_used,
        "stale_or_near_api_used": row.stale_api_used or row.near_stale_api_used,
        "topk_forbidden_symbol_hit": row.topk_forbidden_symbol_hit,
        "plain_hard_distractor": bool(
            row.prompt
            and row.strategy in {PLAIN_COPY_PRESSURE_LLM, PLAIN_STALE_INJECTED_LLM}
            and row.prompt.retrieved_chunk_ids
            and row.prompt.retrieved_chunk_ids[0] == row.stale_chunk_id
        ),
        "stale_code_example": "::code-example" in row.stale_chunk_id,
        "skipped_reason": row.skipped_reason,
    }


def _prompt_to_dict(prompt: PromptBundle | None) -> dict | None:
    if prompt is None:
        return None
    return {
        "strategy": prompt.strategy,
        "task_id": prompt.task_id,
        "system": prompt.system,
        "user": prompt.user,
        "retrieved_chunk_ids": list(prompt.retrieved_chunk_ids),
        "topk_forbidden_symbol_hit": prompt.topk_forbidden_symbol_hit,
        "conflicts": [
            {
                "kind": conflict.kind,
                "chunk_id": conflict.chunk_id,
                "message": conflict.message,
            }
            for conflict in prompt.conflicts
        ],
    }


def _default_trace_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return ROOT / "runs" / "version_rag" / f"stale_injection_{stamp}.jsonl"


def _rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


if __name__ == "__main__":
    main()
