from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_FINAL = "version-filtered-rag-classified-repair-select-llm"
NO_FORBIDDEN = "version-filtered-rag-classified-repair-select-no-forbidden-llm"

ROWS = (
    (
        "DeepSeek V3.2",
        "deepseek/deepseek-v3.2-20251201",
        ROOT / "runs/version_rag/llm_generation_045_openrouter_deepseek_deepseek-v3.2-20251201_stage2_150_panel.jsonl",
        ROOT / "runs/version_rag/llm_generation_060_openrouter_deepseek_deepseek-v3.2-20251201_stage2_no_forbidden.jsonl",
    ),
    (
        "Mistral-Nemo",
        "mistralai/mistral-nemo",
        ROOT / "runs/version_rag/llm_generation_045_openrouter_mistralai_mistral-nemo_stage2_150_panel.jsonl",
        ROOT / "runs/version_rag/llm_generation_060_openrouter_mistralai_mistral-nemo_stage2_no_forbidden.jsonl",
    ),
    (
        "Qwen2.5 7B",
        "qwen/qwen-2.5-7b-instruct",
        ROOT / "runs/version_rag/llm_generation_045_openrouter_qwen_qwen-2.5-7b-instruct_stage2_150_panel.jsonl",
        ROOT / "runs/version_rag/llm_generation_060_openrouter_qwen_qwen-2.5-7b-instruct_stage2_no_forbidden.jsonl",
    ),
    (
        "Qwen3-Coder",
        "qwen/qwen3-coder-30b-a3b-instruct",
        ROOT / "runs/version_rag/llm_generation_045_openrouter_qwen_qwen3-coder-30b-a3b-instruct_stage2_150_panel.jsonl",
        ROOT / "runs/version_rag/llm_generation_060_openrouter_qwen_qwen3-coder-30b-a3b-instruct_stage2_no_forbidden.jsonl",
    ),
)


@dataclass(frozen=True)
class Summary:
    tasks: int
    pass_sf: int
    stale_or_near: int
    repair_attempts: int
    avg_tokens: float


def main() -> None:
    out = ROOT / "paper/aaai2026/figures/source_data/no_forbidden_ablation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model_label",
                "model_id",
                "prompt_condition",
                "strategy",
                "tasks",
                "pass_sf",
                "stale_or_near",
                "repair_attempts",
                "avg_tokens",
            ],
        )
        writer.writeheader()
        for label, model_id, original_path, no_forbidden_path in ROWS:
            for condition, strategy, path in (
                ("Original Final", ORIGINAL_FINAL, original_path),
                ("No forbidden-list prompt", NO_FORBIDDEN, no_forbidden_path),
            ):
                summary = summarize(path, strategy)
                writer.writerow(
                    {
                        "model_label": label,
                        "model_id": model_id,
                        "prompt_condition": condition,
                        "strategy": strategy,
                        "tasks": summary.tasks,
                        "pass_sf": summary.pass_sf,
                        "stale_or_near": summary.stale_or_near,
                        "repair_attempts": summary.repair_attempts,
                        "avg_tokens": f"{summary.avg_tokens:.1f}",
                    }
                )
    print(out)


def summarize(path: Path, strategy: str) -> Summary:
    rows = [row for row in load_rows(path) if row.get("strategy") == strategy]
    deduped = {str(row["task_id"]): row for row in rows}
    if len(deduped) != 150:
        raise SystemExit(f"Expected 150 unique rows for {strategy} in {path}, got {len(deduped)}")
    values = list(deduped.values())
    return Summary(
        tasks=len(values),
        pass_sf=sum(bool(row.get("pass_and_stale_free")) for row in values),
        stale_or_near=sum(bool(row.get("stale_or_near_api_used")) for row in values),
        repair_attempts=sum(bool(row.get("repair_attempted")) for row in values),
        avg_tokens=sum(int(row.get("total_tokens") or 0) for row in values) / len(values),
    )


def load_rows(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


if __name__ == "__main__":
    main()
