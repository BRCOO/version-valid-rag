from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from version_rag.conflicts import detect_conflicts
from version_rag.data import load_chunks, load_tasks
from version_rag.retriever import LexicalRetriever


def main() -> None:
    chunks = load_chunks(ROOT / "data" / "version_rag" / "evidence_chunks.jsonl")
    tasks = load_tasks(ROOT / "data" / "version_rag" / "tasks.jsonl")
    retriever = LexicalRetriever(chunks)

    for task in tasks:
        plain = retriever.search(task, top_k=3, version_aware=False)
        aware = retriever.search(task, top_k=3, version_aware=True)
        print(f"\nTASK {task.task_id}: {task.package} target={task.target_version}")
        print(f"query: {task.query}")
        print("plain top chunks:")
        for result in plain:
            print(f"  {result.chunk.chunk_id:20s} score={result.final_score:.3f} reasons={','.join(result.reasons)}")
        print("version-aware top chunks:")
        for result in aware:
            print(f"  {result.chunk.chunk_id:20s} score={result.final_score:.3f} reasons={','.join(result.reasons)}")
        conflicts = detect_conflicts(task, [result.chunk for result in aware])
        if conflicts:
            print("conflicts in version-aware top chunks:")
            for conflict in conflicts:
                print(f"  {conflict.kind}: {conflict.chunk_id} - {conflict.message}")


if __name__ == "__main__":
    main()
