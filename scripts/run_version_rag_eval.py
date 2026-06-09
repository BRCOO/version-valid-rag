from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from version_rag.data import load_chunks, load_tasks
from version_rag.evaluation import evaluate_retriever, summarize
from version_rag.retriever import LexicalRetriever


def main() -> None:
    chunks = load_chunks(ROOT / "data" / "version_rag" / "evidence_chunks.jsonl")
    tasks = load_tasks(ROOT / "data" / "version_rag" / "tasks.jsonl")
    retriever = LexicalRetriever(chunks)

    plain_rows = evaluate_retriever(retriever, tasks, top_k=3, version_aware=False)
    aware_rows = evaluate_retriever(retriever, tasks, top_k=3, version_aware=True)

    print("Per-task results")
    print(
        "mode,task_id,top1_chunk,top1_compatible,top1_expected_symbol,"
        "compatible_mrr,expected_symbol_mrr,topk_compatible_coverage,"
        "topk_expected_symbol_coverage,topk_conflicts,topk_conflict_density,"
        "topk_forbidden,topk_forbidden_density"
    )
    for row in plain_rows + aware_rows:
        print(
            f"{row.mode},{row.task_id},{row.top1_chunk_id},"
            f"{int(row.top1_compatible)},{int(row.top1_expected_symbol_hit)},"
            f"{row.compatible_mrr:.3f},{row.expected_symbol_mrr:.3f},"
            f"{row.topk_compatible_coverage:.3f},{row.topk_expected_symbol_coverage:.3f},"
            f"{row.topk_conflict_count},{row.topk_conflict_density:.3f},"
            f"{int(row.topk_forbidden_symbol_hit)},{row.topk_forbidden_symbol_density:.3f}"
        )

    print("\nSummary")
    print(
        "mode,tasks,top1_compatible,top1_expected_symbol,compatible_mrr,"
        "expected_symbol_mrr,topk_compatible_coverage,topk_expected_symbol_coverage,"
        "topk_conflict,topk_conflict_density,topk_forbidden,topk_forbidden_density"
    )
    for summary in [summarize(plain_rows), summarize(aware_rows)]:
        print(
            f"{summary.mode},{summary.task_count},"
            f"{summary.top1_compatible_rate:.3f},"
            f"{summary.top1_expected_symbol_rate:.3f},"
            f"{summary.compatible_mrr:.3f},"
            f"{summary.expected_symbol_mrr:.3f},"
            f"{summary.topk_compatible_coverage:.3f},"
            f"{summary.topk_expected_symbol_coverage:.3f},"
            f"{summary.topk_conflict_rate:.3f},"
            f"{summary.topk_conflict_density:.3f},"
            f"{summary.topk_forbidden_symbol_rate:.3f},"
            f"{summary.topk_forbidden_symbol_density:.3f}"
        )


if __name__ == "__main__":
    main()
