from __future__ import annotations

from dataclasses import dataclass

from .conflicts import detect_conflicts
from .models import EvidenceChunk, Task
from .retriever import LexicalRetriever
from .versioning import VersionConstraint


@dataclass(frozen=True)
class TaskEval:
    task_id: str
    mode: str
    top1_chunk_id: str | None
    top1_compatible: bool
    top1_expected_symbol_hit: bool
    compatible_mrr: float
    expected_symbol_mrr: float
    topk_compatible_coverage: float
    topk_expected_symbol_coverage: float
    topk_conflict_count: int
    topk_conflict_density: float
    topk_forbidden_symbol_hit: bool
    topk_forbidden_symbol_density: float


@dataclass(frozen=True)
class EvalSummary:
    mode: str
    task_count: int
    top1_compatible_rate: float
    top1_expected_symbol_rate: float
    compatible_mrr: float
    expected_symbol_mrr: float
    topk_compatible_coverage: float
    topk_expected_symbol_coverage: float
    topk_conflict_rate: float
    topk_conflict_density: float
    topk_forbidden_symbol_rate: float
    topk_forbidden_symbol_density: float


def evaluate_retriever(
    retriever: LexicalRetriever,
    tasks: list[Task],
    top_k: int = 3,
    version_aware: bool = True,
) -> list[TaskEval]:
    mode = "version-aware" if version_aware else "plain"
    rows: list[TaskEval] = []
    for task in tasks:
        results = retriever.search(task, top_k=top_k, version_aware=version_aware)
        chunks = [result.chunk for result in results]
        top = chunks[0] if chunks else None
        conflicts = detect_conflicts(task, chunks)
        topk_size = max(len(chunks), 1)
        forbidden_conflicts = [conflict for conflict in conflicts if conflict.kind == "forbidden-symbol"]
        rows.append(
            TaskEval(
                task_id=task.task_id,
                mode=mode,
                top1_chunk_id=top.chunk_id if top else None,
                top1_compatible=_is_compatible(top, task) if top else False,
                top1_expected_symbol_hit=_has_expected_symbol(top, task) if top else False,
                compatible_mrr=_reciprocal_rank(chunks, task, _is_compatible),
                expected_symbol_mrr=_reciprocal_rank(chunks, task, _has_expected_symbol),
                topk_compatible_coverage=sum(_is_compatible(chunk, task) for chunk in chunks) / topk_size,
                topk_expected_symbol_coverage=sum(_has_expected_symbol(chunk, task) for chunk in chunks) / topk_size,
                topk_conflict_count=len(conflicts),
                topk_conflict_density=len(conflicts) / topk_size,
                topk_forbidden_symbol_hit=bool(forbidden_conflicts),
                topk_forbidden_symbol_density=len(forbidden_conflicts) / topk_size,
            )
        )
    return rows


def summarize(rows: list[TaskEval]) -> EvalSummary:
    if not rows:
        return EvalSummary("", 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    total = len(rows)
    mode = rows[0].mode
    return EvalSummary(
        mode=mode,
        task_count=total,
        top1_compatible_rate=sum(row.top1_compatible for row in rows) / total,
        top1_expected_symbol_rate=sum(row.top1_expected_symbol_hit for row in rows) / total,
        compatible_mrr=sum(row.compatible_mrr for row in rows) / total,
        expected_symbol_mrr=sum(row.expected_symbol_mrr for row in rows) / total,
        topk_compatible_coverage=sum(row.topk_compatible_coverage for row in rows) / total,
        topk_expected_symbol_coverage=sum(row.topk_expected_symbol_coverage for row in rows) / total,
        topk_conflict_rate=sum(row.topk_conflict_count > 0 for row in rows) / total,
        topk_conflict_density=sum(row.topk_conflict_density for row in rows) / total,
        topk_forbidden_symbol_rate=sum(row.topk_forbidden_symbol_hit for row in rows) / total,
        topk_forbidden_symbol_density=sum(row.topk_forbidden_symbol_density for row in rows) / total,
    )


def _is_compatible(chunk: EvidenceChunk, task: Task) -> bool:
    try:
        return VersionConstraint(chunk.version_range).matches(task.target_version)
    except ValueError:
        return False


def _has_expected_symbol(chunk: EvidenceChunk, task: Task) -> bool:
    expected = {symbol.lower() for symbol in task.expected_symbols}
    actual = {symbol.lower() for symbol in chunk.symbols}
    return bool(expected.intersection(actual))


def _reciprocal_rank(chunks: list[EvidenceChunk], task: Task, predicate) -> float:
    for index, chunk in enumerate(chunks, start=1):
        if predicate(chunk, task):
            return 1.0 / index
    return 0.0
