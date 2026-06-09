from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from version_rag.data import load_chunks, load_tasks
from version_rag.prompts import DIRECT_LLM, PLAIN_RAG_LLM, VERSION_AWARE_RAG_LLM, build_generation_prompt
from version_rag.retriever import LexicalRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Build package-grouped prompts for subagent code generation.")
    parser.add_argument("--tasks", default=str(ROOT / "data" / "version_rag" / "tasks.jsonl"))
    parser.add_argument("--chunks", default=str(ROOT / "data" / "version_rag" / "evidence_chunks.jsonl"))
    parser.add_argument("--out-dir", default=str(ROOT / "runs" / "version_rag"))
    parser.add_argument("--prefix", default="subagent_010")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    tasks = load_tasks(args.tasks)
    chunks = load_chunks(args.chunks)
    retriever = LexicalRetriever(chunks)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    strategies = {
        "direct": DIRECT_LLM,
        "plain-rag": PLAIN_RAG_LLM,
        "version-aware-rag": VERSION_AWARE_RAG_LLM,
    }
    grouped = defaultdict(list)
    for task in tasks:
        grouped[task.package].append(task)

    for strategy_name, prompt_strategy in strategies.items():
        for package, package_tasks in sorted(grouped.items()):
            rows = []
            for task in package_tasks:
                prompt = build_generation_prompt(
                    task,
                    prompt_strategy,
                    retriever,
                    top_k=args.top_k,
                )
                row = {
                    "task_id": task.task_id,
                    "package": task.package,
                    "target_version": task.target_version,
                    "query": task.query,
                    "user_prompt": _downgrade_for_baseline(
                        prompt.user,
                        strategy_name,
                        task_id=task.task_id,
                    ),
                }
                if strategy_name == "version-aware-rag":
                    row.update(
                        {
                            "expected_symbols": list(task.expected_symbols),
                            "forbidden_symbols": list(task.forbidden_symbols),
                            "retrieved_chunk_ids": list(prompt.retrieved_chunk_ids),
                            "topk_forbidden_symbol_hit": prompt.topk_forbidden_symbol_hit,
                        }
                    )
                rows.append(row)
            path = out_dir / f"{args.prefix}_{strategy_name}_prompts_{_slug(package)}.json"
            path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            print(path)


def _downgrade_for_baseline(user_prompt: str, strategy_name: str, task_id: str) -> str:
    if strategy_name == "version-aware-rag":
        return user_prompt
    lines = user_prompt.splitlines()
    kept = []
    skip_conflicts = False
    for line in lines:
        if line.startswith("Expected API symbols:"):
            continue
        if line.startswith("Do not use these stale or forbidden API symbols:"):
            continue
        if line.startswith("Detected evidence conflicts or stale-evidence warnings:"):
            skip_conflicts = True
            continue
        if skip_conflicts:
            if line.startswith("- "):
                continue
            skip_conflicts = False
        kept.append(line)
    text = "\n".join(kept)
    if strategy_name == "direct":
        start = text.find("\n\nRetrieved evidence:")
        if start != -1:
            end_marker = "\n\nLocal execution constraint:"
            end = text.find(end_marker, start)
            if end == -1:
                end_marker = "\n\nWrite a minimal self-contained"
                end = text.find(end_marker, start)
            if end != -1:
                text = text[:start] + text[end:]
    return _compact_blank_lines(text).strip()


def _compact_blank_lines(text: str) -> str:
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text


def _slug(value: str) -> str:
    return value.replace("/", "-").replace("\\", "-")


if __name__ == "__main__":
    main()
