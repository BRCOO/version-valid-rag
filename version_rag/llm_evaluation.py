from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .backends import BackendResponse, GeneratorBackend
from .environments import RuntimeEnvironment, find_environment
from .generation import contains_forbidden_symbol, contains_near_stale_symbol
from .models import Task, ValidationCase
from .prompts import (
    DEFAULT_LLM_STRATEGIES,
    REPAIR_LLM_STRATEGIES,
    VERSION_AWARE_RAG_LLM,
    VERSION_AWARE_REPAIR_LLM,
    VERSION_FILTERED_SELF_DEBUG_REPAIR_LLM,
    VERSION_FILTERED_CLASSIFIED_REPAIR_LLM,
    VERSION_FILTERED_CLASSIFIED_SELECT_NO_FORBIDDEN_REPAIR_LLM,
    VERSION_FILTERED_CLASSIFIED_SELECT_REPAIR_LLM,
    VERSION_FILTERED_CLASSIFIED_STALE_GUARD_REPAIR_LLM,
    VERSION_FILTERED_RAG_LLM,
    VERSION_FILTERED_REPAIR_LLM,
    PromptBundle,
    build_generation_prompt,
    build_repair_prompt,
)
from .retriever import LexicalRetriever
from .validator import ValidationResult, validate_python_snippet


@dataclass(frozen=True)
class LLMGenerationRow:
    task: Task
    strategy: str
    prompt: PromptBundle | None
    response: BackendResponse | None
    validation: ValidationResult | None
    stale_api_used: bool
    near_stale_api_used: bool = False
    repair_attempted: bool = False
    repair_success: bool = False
    repair_prompt: PromptBundle | None = None
    repair_response: BackendResponse | None = None
    initial_validation: ValidationResult | None = None
    stale_guard_triggered: bool = False
    stale_guard_prompt: PromptBundle | None = None
    stale_guard_response: BackendResponse | None = None
    stale_guard_validation: ValidationResult | None = None
    selected_candidate: str = "final"
    skipped_reason: str | None = None

    @property
    def passed(self) -> bool:
        return bool(self.validation and self.validation.passed)

    @property
    def prompt_tokens(self) -> int:
        total = self.response.prompt_tokens if self.response else 0
        if self.repair_response:
            total += self.repair_response.prompt_tokens
        if self.stale_guard_response:
            total += self.stale_guard_response.prompt_tokens
        return total

    @property
    def completion_tokens(self) -> int:
        total = self.response.completion_tokens if self.response else 0
        if self.repair_response:
            total += self.repair_response.completion_tokens
        if self.stale_guard_response:
            total += self.stale_guard_response.completion_tokens
        return total

    @property
    def total_tokens(self) -> int:
        total = self.response.total_tokens if self.response else 0
        if self.repair_response:
            total += self.repair_response.total_tokens
        if self.stale_guard_response:
            total += self.stale_guard_response.total_tokens
        return total

    @property
    def latency_ms(self) -> int:
        total = self.response.latency_ms if self.response else 0
        if self.repair_response:
            total += self.repair_response.latency_ms
        if self.stale_guard_response:
            total += self.stale_guard_response.latency_ms
        return total


@dataclass(frozen=True)
class LLMGenerationSummary:
    strategy: str
    task_count: int
    ran_count: int
    skipped_count: int
    pass_rate: float
    pass_and_stale_free_rate: float
    stale_api_rate: float
    near_stale_api_rate: float
    stale_or_near_api_rate: float
    topk_forbidden_rate: float
    repair_attempt_rate: float
    repair_success_rate: float
    avg_prompt_tokens: float
    avg_completion_tokens: float
    avg_total_tokens: float
    avg_latency_ms: float


@dataclass(frozen=True)
class _CandidateState:
    name: str
    response: BackendResponse
    validation: ValidationResult
    stale_api_used: bool
    near_stale_api_used: bool

    @property
    def pass_and_stale_free(self) -> bool:
        return self.validation.passed and not self.stale_api_used and not self.near_stale_api_used


def evaluate_llm_generation(
    tasks: list[Task],
    cases: list[ValidationCase],
    retriever: LexicalRetriever,
    environments: list[RuntimeEnvironment],
    backend: GeneratorBackend,
    strategies: tuple[str, ...] = DEFAULT_LLM_STRATEGIES,
    top_k: int = 3,
    use_current_python: bool = False,
    timeout_seconds: int = 10,
    trace_path: str | Path | None = None,
    skip_completed: set[tuple[str, str]] | None = None,
    trace_append: bool = False,
) -> list[LLMGenerationRow]:
    case_by_task = {case.task_id: case for case in cases}
    skip_completed = skip_completed or set()
    rows: list[LLMGenerationRow] = []
    trace_handle = None
    if trace_path is not None:
        path = Path(trace_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        trace_handle = path.open("a" if trace_append else "w", encoding="utf-8")
    try:
        for strategy in strategies:
            for task in tasks:
                if (strategy, task.task_id) in skip_completed:
                    continue
                case = case_by_task.get(task.task_id)
                if case is None:
                    row = _skipped_row(task, strategy, "missing-validation-case")
                    rows.append(row)
                    _write_trace(trace_handle, row)
                    continue
                python_executable, skipped_reason = _python_for_case(
                    case,
                    environments,
                    use_current_python=use_current_python,
                )
                if skipped_reason is not None:
                    row = _skipped_row(task, strategy, skipped_reason)
                    rows.append(row)
                    _write_trace(trace_handle, row)
                    continue
                if strategy in REPAIR_LLM_STRATEGIES:
                    row = _evaluate_repair(
                        task=task,
                        case=case,
                        retriever=retriever,
                        backend=backend,
                        strategy=strategy,
                        python_executable=python_executable,
                        top_k=top_k,
                        timeout_seconds=timeout_seconds,
                    )
                else:
                    row = _evaluate_once(
                        task=task,
                        case=case,
                        retriever=retriever,
                        backend=backend,
                        strategy=strategy,
                        python_executable=python_executable,
                        top_k=top_k,
                        timeout_seconds=timeout_seconds,
                    )
                rows.append(row)
                _write_trace(trace_handle, row)
    finally:
        if trace_handle is not None:
            trace_handle.close()
    return rows


def summarize_llm_generation(rows: list[LLMGenerationRow]) -> list[LLMGenerationSummary]:
    summaries: list[LLMGenerationSummary] = []
    strategies = []
    for row in rows:
        if row.strategy not in strategies:
            strategies.append(row.strategy)
    for strategy in strategies:
        strategy_rows = [row for row in rows if row.strategy == strategy]
        ran = [row for row in strategy_rows if row.validation is not None]
        retrieval_rows = [row for row in ran if row.prompt and row.prompt.retrieved_chunk_ids]
        repair_attempts = [row for row in ran if row.repair_attempted]
        summaries.append(
            LLMGenerationSummary(
                strategy=strategy,
                task_count=len(strategy_rows),
                ran_count=len(ran),
                skipped_count=len(strategy_rows) - len(ran),
                pass_rate=_rate(sum(row.passed for row in ran), len(ran)),
                pass_and_stale_free_rate=_rate(
                    sum(
                        row.passed and not row.stale_api_used and not row.near_stale_api_used
                        for row in ran
                    ),
                    len(ran),
                ),
                stale_api_rate=_rate(sum(row.stale_api_used for row in ran), len(ran)),
                near_stale_api_rate=_rate(sum(row.near_stale_api_used for row in ran), len(ran)),
                stale_or_near_api_rate=_rate(
                    sum(row.stale_api_used or row.near_stale_api_used for row in ran),
                    len(ran),
                ),
                topk_forbidden_rate=_rate(
                    sum(bool(row.prompt and row.prompt.topk_forbidden_symbol_hit) for row in retrieval_rows),
                    len(retrieval_rows),
                ),
                repair_attempt_rate=_rate(len(repair_attempts), len(ran)),
                repair_success_rate=_rate(sum(row.repair_success for row in repair_attempts), len(repair_attempts)),
                avg_prompt_tokens=_mean([row.prompt_tokens for row in ran]),
                avg_completion_tokens=_mean([row.completion_tokens for row in ran]),
                avg_total_tokens=_mean([row.total_tokens for row in ran]),
                avg_latency_ms=_mean([row.latency_ms for row in ran]),
            )
        )
    return summaries


def _evaluate_once(
    task: Task,
    case: ValidationCase,
    retriever: LexicalRetriever,
    backend: GeneratorBackend,
    strategy: str,
    python_executable: str | None,
    top_k: int,
    timeout_seconds: int,
) -> LLMGenerationRow:
    prompt = build_generation_prompt(task, strategy, retriever, top_k=top_k)
    response = backend.generate(prompt, task, case)
    validation = validate_python_snippet(
        response.code,
        timeout_seconds=timeout_seconds,
        python_executable=python_executable,
    )
    stale_api_used = contains_forbidden_symbol(response.code, task)
    near_stale_api_used = contains_near_stale_symbol(response.code, task)
    return LLMGenerationRow(
        task=task,
        strategy=strategy,
        prompt=prompt,
        response=response,
        validation=validation,
        stale_api_used=stale_api_used,
        near_stale_api_used=near_stale_api_used,
    )


def _evaluate_repair(
    task: Task,
    case: ValidationCase,
    retriever: LexicalRetriever,
    backend: GeneratorBackend,
    strategy: str,
    python_executable: str | None,
    top_k: int,
    timeout_seconds: int,
) -> LLMGenerationRow:
    initial_strategy = _initial_strategy_for_repair(strategy)
    initial_prompt = build_generation_prompt(
        task,
        initial_strategy,
        retriever,
        top_k=top_k,
    )
    initial_response = backend.generate(initial_prompt, task, case)
    initial_validation = validate_python_snippet(
        initial_response.code,
        timeout_seconds=timeout_seconds,
        python_executable=python_executable,
    )
    initial_candidate = _candidate_state(
        "initial",
        initial_response,
        initial_validation,
        task,
    )
    if initial_candidate.pass_and_stale_free:
        return LLMGenerationRow(
            task=task,
            strategy=strategy,
            prompt=initial_prompt,
            response=initial_response,
            validation=initial_validation,
            stale_api_used=False,
            near_stale_api_used=False,
            selected_candidate="initial",
        )

    repair_prompt = build_repair_prompt(
        task=task,
        retriever=retriever,
        previous_code=initial_response.code,
        validation_stdout=initial_validation.stdout,
        validation_stderr=initial_validation.stderr,
        stale_api_used=initial_candidate.stale_api_used or initial_candidate.near_stale_api_used,
        top_k=top_k,
        strategy=strategy,
        retrieval_strategy=initial_strategy,
    )
    repair_response = backend.generate(repair_prompt, task, case)
    repair_validation = validate_python_snippet(
        repair_response.code,
        timeout_seconds=timeout_seconds,
        python_executable=python_executable,
    )
    repair_candidate = _candidate_state(
        "repair",
        repair_response,
        repair_validation,
        task,
    )
    if (
        strategy in {
            VERSION_FILTERED_CLASSIFIED_STALE_GUARD_REPAIR_LLM,
            VERSION_FILTERED_CLASSIFIED_SELECT_REPAIR_LLM,
            VERSION_FILTERED_CLASSIFIED_SELECT_NO_FORBIDDEN_REPAIR_LLM,
        }
        and (repair_candidate.stale_api_used or repair_candidate.near_stale_api_used)
    ):
        stale_guard_prompt = build_repair_prompt(
            task=task,
            retriever=retriever,
            previous_code=repair_response.code,
            validation_stdout=repair_validation.stdout,
            validation_stderr=repair_validation.stderr,
            stale_api_used=True,
            top_k=top_k,
            strategy=strategy,
            retrieval_strategy=initial_strategy,
        )
        stale_guard_response = backend.generate(stale_guard_prompt, task, case)
        stale_guard_validation = validate_python_snippet(
            stale_guard_response.code,
            timeout_seconds=timeout_seconds,
            python_executable=python_executable,
        )
        stale_guard_candidate = _candidate_state(
            "stale_guard",
            stale_guard_response,
            stale_guard_validation,
            task,
        )
        if strategy in {
            VERSION_FILTERED_CLASSIFIED_SELECT_REPAIR_LLM,
            VERSION_FILTERED_CLASSIFIED_SELECT_NO_FORBIDDEN_REPAIR_LLM,
        }:
            candidates = (initial_candidate, repair_candidate, stale_guard_candidate)
            selected = _select_pass_and_stale_free_candidate(candidates)
            final = selected or _select_stale_free_candidate(candidates)
            rejected = final is None
            final_validation = final.validation if final else _rejected_validation(python_executable)
            return LLMGenerationRow(
                task=task,
                strategy=strategy,
                prompt=initial_prompt,
                response=initial_response,
                validation=final_validation,
                stale_api_used=False if rejected else final.stale_api_used,
                near_stale_api_used=False if rejected else final.near_stale_api_used,
                repair_attempted=True,
                repair_success=selected is not None and selected.name != "initial",
                repair_prompt=repair_prompt,
                repair_response=repair_response,
                initial_validation=initial_validation,
                stale_guard_triggered=True,
                stale_guard_prompt=stale_guard_prompt,
                stale_guard_response=stale_guard_response,
                stale_guard_validation=stale_guard_validation,
                selected_candidate=selected.name if selected else (final.name if final else "rejected"),
            )
        return LLMGenerationRow(
            task=task,
            strategy=strategy,
            prompt=initial_prompt,
            response=initial_response,
            validation=stale_guard_candidate.validation,
            stale_api_used=stale_guard_candidate.stale_api_used,
            near_stale_api_used=stale_guard_candidate.near_stale_api_used,
            repair_attempted=True,
            repair_success=stale_guard_candidate.pass_and_stale_free,
            repair_prompt=repair_prompt,
            repair_response=repair_response,
            initial_validation=initial_validation,
            stale_guard_triggered=True,
            stale_guard_prompt=stale_guard_prompt,
            stale_guard_response=stale_guard_response,
            stale_guard_validation=stale_guard_validation,
            selected_candidate="stale_guard",
        )
    if strategy in {
        VERSION_FILTERED_CLASSIFIED_SELECT_REPAIR_LLM,
        VERSION_FILTERED_CLASSIFIED_SELECT_NO_FORBIDDEN_REPAIR_LLM,
    }:
        candidates = (initial_candidate, repair_candidate)
        selected = _select_pass_and_stale_free_candidate(candidates)
        final = selected or _select_stale_free_candidate(candidates)
        rejected = final is None
        final_validation = final.validation if final else _rejected_validation(python_executable)
        return LLMGenerationRow(
            task=task,
            strategy=strategy,
            prompt=initial_prompt,
            response=initial_response,
            validation=final_validation,
            stale_api_used=False if rejected else final.stale_api_used,
            near_stale_api_used=False if rejected else final.near_stale_api_used,
            repair_attempted=True,
            repair_success=selected is not None and selected.name != "initial",
            repair_prompt=repair_prompt,
            repair_response=repair_response,
            initial_validation=initial_validation,
            selected_candidate=selected.name if selected else (final.name if final else "rejected"),
        )
    return LLMGenerationRow(
        task=task,
        strategy=strategy,
        prompt=initial_prompt,
        response=initial_response,
        validation=repair_validation,
        stale_api_used=repair_candidate.stale_api_used,
        near_stale_api_used=repair_candidate.near_stale_api_used,
        repair_attempted=True,
        repair_success=repair_candidate.pass_and_stale_free,
        repair_prompt=repair_prompt,
        repair_response=repair_response,
        initial_validation=initial_validation,
        selected_candidate="repair",
    )


def _initial_strategy_for_repair(strategy: str) -> str:
    if strategy == VERSION_AWARE_REPAIR_LLM:
        return VERSION_AWARE_RAG_LLM
    if strategy in {
        VERSION_FILTERED_REPAIR_LLM,
        VERSION_FILTERED_SELF_DEBUG_REPAIR_LLM,
        VERSION_FILTERED_CLASSIFIED_REPAIR_LLM,
        VERSION_FILTERED_CLASSIFIED_STALE_GUARD_REPAIR_LLM,
        VERSION_FILTERED_CLASSIFIED_SELECT_REPAIR_LLM,
        VERSION_FILTERED_CLASSIFIED_SELECT_NO_FORBIDDEN_REPAIR_LLM,
    }:
        return VERSION_FILTERED_RAG_LLM
    raise ValueError(f"Unsupported repair strategy: {strategy}")


def _python_for_case(
    case: ValidationCase,
    environments: list[RuntimeEnvironment],
    use_current_python: bool,
) -> tuple[str | None, str | None]:
    if use_current_python:
        return None, None
    environment = find_environment(environments, case.package, case.target_version)
    if environment is None:
        return None, "missing-environment"
    return environment.python_executable, None


def _skipped_row(task: Task, strategy: str, reason: str) -> LLMGenerationRow:
    return LLMGenerationRow(
        task=task,
        strategy=strategy,
        prompt=None,
        response=None,
        validation=None,
        stale_api_used=False,
        skipped_reason=reason,
    )


def _write_trace(handle, row: LLMGenerationRow) -> None:
    if handle is None:
        return
    handle.write(json.dumps(row_to_trace(row), ensure_ascii=False) + "\n")
    handle.flush()


def row_to_trace(row: LLMGenerationRow) -> dict:
    validation = _validation_to_dict(row.validation)
    initial_validation = _validation_to_dict(row.initial_validation)
    return {
        "created_at": int(time.time()),
        "strategy": row.strategy,
        "task_id": row.task.task_id,
        "package": row.task.package,
        "target_version": row.task.target_version,
        "query": row.task.query,
        "expected_symbols": list(row.task.expected_symbols),
        "forbidden_symbols": list(row.task.forbidden_symbols),
        "prompt": _prompt_to_dict(row.prompt),
        "response": _response_to_dict(row.response),
        "validation": validation,
        "passed": row.passed,
        "stale_api_used": row.stale_api_used,
        "near_stale_api_used": row.near_stale_api_used,
        "stale_or_near_api_used": row.stale_api_used or row.near_stale_api_used,
        "pass_and_stale_free": row.passed and not row.stale_api_used and not row.near_stale_api_used,
        "repair_attempted": row.repair_attempted,
        "repair_success": row.repair_success,
        "repair_prompt": _prompt_to_dict(row.repair_prompt),
        "repair_response": _response_to_dict(row.repair_response),
        "initial_validation": initial_validation,
        "stale_guard_triggered": row.stale_guard_triggered,
        "stale_guard_prompt": _prompt_to_dict(row.stale_guard_prompt),
        "stale_guard_response": _response_to_dict(row.stale_guard_response),
        "stale_guard_validation": _validation_to_dict(row.stale_guard_validation),
        "selected_candidate": row.selected_candidate,
        "skipped_reason": row.skipped_reason,
        "prompt_tokens": row.prompt_tokens,
        "completion_tokens": row.completion_tokens,
        "total_tokens": row.total_tokens,
        "latency_ms": row.latency_ms,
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
        "conflicts": [asdict(conflict) for conflict in prompt.conflicts],
        "previous_code": prompt.previous_code,
        "validation_stdout": prompt.validation_stdout,
        "validation_stderr": prompt.validation_stderr,
        "stale_api_used": prompt.stale_api_used,
    }


def _response_to_dict(response: BackendResponse | None) -> dict | None:
    if response is None:
        return None
    return {
        "backend": response.backend,
        "model": response.model,
        "code": response.code,
        "raw_text": response.raw_text,
        "prompt_tokens": response.prompt_tokens,
        "completion_tokens": response.completion_tokens,
        "total_tokens": response.total_tokens,
        "latency_ms": response.latency_ms,
        "metadata": response.metadata,
    }


def _validation_to_dict(validation: ValidationResult | None) -> dict | None:
    if validation is None:
        return None
    return {
        "passed": validation.passed,
        "returncode": validation.returncode,
        "stdout": validation.stdout,
        "stderr": validation.stderr,
        "python_executable": validation.python_executable,
    }


def _candidate_state(
    name: str,
    response: BackendResponse,
    validation: ValidationResult,
    task: Task,
) -> _CandidateState:
    return _CandidateState(
        name=name,
        response=response,
        validation=validation,
        stale_api_used=contains_forbidden_symbol(response.code, task),
        near_stale_api_used=contains_near_stale_symbol(response.code, task),
    )


def _select_pass_and_stale_free_candidate(candidates: tuple[_CandidateState, ...]) -> _CandidateState | None:
    for candidate in candidates:
        if candidate.pass_and_stale_free:
            return candidate
    return None


def _select_stale_free_candidate(candidates: tuple[_CandidateState, ...]) -> _CandidateState | None:
    for candidate in candidates:
        if not candidate.stale_api_used and not candidate.near_stale_api_used:
            return candidate
    return None


def _rejected_validation(python_executable: str | None) -> ValidationResult:
    return ValidationResult(
        passed=False,
        returncode=1,
        stdout="",
        stderr="Rejected: no generated candidate was both executable and stale-free.",
        python_executable=python_executable or "",
    )


def _rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _mean(values: list[int]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)
