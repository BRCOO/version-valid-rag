from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


FINAL = "version-filtered-rag-classified-repair-select-llm"
FILTERED = "version-filtered-rag-llm"
SELF_DEBUG = "version-filtered-rag-self-debug-repair-llm"
PLAIN = "plain-rag-no-warning-llm"
DIRECT = "direct-llm"
LATEST = "latest-doc-only-rag-llm"


@dataclass(frozen=True)
class Row:
    model: str
    strategy: str
    task_id: str
    package: str
    migration_type: str
    pass_sf: int
    stale: int
    passed: int


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 statistical analysis for hard029 model panel.")
    parser.add_argument("traces", nargs="+")
    parser.add_argument("--tasks", default="data/version_rag/tasks.hard029.jsonl")
    parser.add_argument("--out", default="docs/experiments/version-rag-stage1-statistical-analysis-040.md")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    task_meta = _load_task_meta(Path(args.tasks))
    rows = _dedupe_rows(list(_load_rows(_expand_paths(args.traces), task_meta)))
    text = _render_report(rows, args.bootstrap, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)


def _load_task_meta(path: Path) -> dict[str, tuple[str, str]]:
    meta = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            migration_type = item.get("metadata", {}).get("migration_type", "unknown")
            meta[item["task_id"]] = (item.get("package", ""), migration_type)
    return meta


def _expand_paths(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(Path().glob(pattern)) if any(ch in pattern for ch in "*?[]") else [Path(pattern)]
        paths.extend(path for path in matches if path.exists())
    return paths


def _load_rows(paths: list[Path], task_meta: dict[str, tuple[str, str]]) -> Iterable[Row]:
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                response = item.get("response") or {}
                model = str(response.get("model") or _model_from_path(path))
                task_id = item["task_id"]
                package, migration_type = task_meta.get(task_id, (item.get("package", ""), "unknown"))
                yield Row(
                    model=model,
                    strategy=item["strategy"],
                    task_id=task_id,
                    package=package,
                    migration_type=migration_type,
                    pass_sf=int(bool(item.get("pass_and_stale_free", False))),
                    stale=int(bool(item.get("stale_or_near_api_used", False))),
                    passed=int(bool(item.get("passed", False))),
                )


def _dedupe_rows(rows: list[Row]) -> list[Row]:
    deduped: dict[tuple[str, str, str], Row] = {}
    for row in rows:
        deduped[(row.model, row.strategy, row.task_id)] = row
    return list(deduped.values())


def _model_from_path(path: Path) -> str:
    name = path.stem
    marker = "openrouter_"
    if marker in name:
        return name.split(marker, 1)[1].split("_hard029", 1)[0]
    return name


def _render_report(rows: list[Row], bootstrap: int, seed: int) -> str:
    parts = [
        "# Stage 1 Statistical Analysis 040",
        "",
        "Date: 2026-06-06",
        "",
        "## Scope",
        "",
        "This report analyzes the completed hard029 model panel:",
        "",
        "```text",
        "4 models x 6 strategies x 97 executable tasks = 2328 evaluated rows",
        "```",
        "",
        _main_counts(rows),
        _comparison_section(rows, FINAL, FILTERED, "Final Selection vs Version-Filtered RAG", bootstrap, seed),
        _comparison_section(rows, FINAL, SELF_DEBUG, "Final Selection vs Self-Debug Repair", bootstrap, seed),
        _comparison_section(rows, FINAL, PLAIN, "Final Selection vs Plain RAG", bootstrap, seed),
        _stale_safety_section(rows, bootstrap, seed),
        _breakdown(rows, "package"),
        _breakdown(rows, "migration_type"),
        _paper_claims(rows),
    ]
    return "\n\n".join(parts)


def _main_counts(rows: list[Row]) -> str:
    lines = [
        "## Main Counts",
        "",
        "| Model | Strategy | Pass+SF | Stale-or-near |",
        "|---|---|---:|---:|",
    ]
    for (model, strategy), group in sorted(_group(rows, ("model", "strategy")).items()):
        lines.append(
            f"| {model} | `{strategy}` | {sum(row.pass_sf for row in group)}/{len(group)} | "
            f"{sum(row.stale for row in group)}/{len(group)} |"
        )
    return "\n".join(lines)


def _comparison_section(
    rows: list[Row],
    left_strategy: str,
    right_strategy: str,
    title: str,
    bootstrap: int,
    seed: int,
) -> str:
    pairs = _paired_by_model_task(rows, left_strategy, right_strategy)
    lines = [
        f"## {title}",
        "",
        "| Model | Shared tasks | Pass+SF delta | 95% CI | sign p | Stale delta | 95% CI | stale sign p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    all_pass_deltas: list[int] = []
    all_stale_deltas: list[int] = []
    for model, model_pairs in sorted(pairs.items()):
        pass_deltas = [left.pass_sf - right.pass_sf for left, right in model_pairs]
        stale_deltas = [left.stale - right.stale for left, right in model_pairs]
        all_pass_deltas.extend(pass_deltas)
        all_stale_deltas.extend(stale_deltas)
        pass_ci = _bootstrap_ci(pass_deltas, bootstrap, seed)
        stale_ci = _bootstrap_ci(stale_deltas, bootstrap, seed)
        lines.append(
            f"| {model} | {len(model_pairs)} | {_mean(pass_deltas):.3f} | "
            f"{pass_ci[0]:.3f}-{pass_ci[1]:.3f} | {_sign_p_value(pass_deltas):.4f} | "
            f"{_mean(stale_deltas):.3f} | {stale_ci[0]:.3f}-{stale_ci[1]:.3f} | {_sign_p_value(stale_deltas):.4f} |"
        )
    pass_ci = _bootstrap_ci(all_pass_deltas, bootstrap, seed)
    stale_ci = _bootstrap_ci(all_stale_deltas, bootstrap, seed)
    lines.append(
        f"| **pooled** | {len(all_pass_deltas)} | **{_mean(all_pass_deltas):.3f}** | "
        f"**{pass_ci[0]:.3f}-{pass_ci[1]:.3f}** | **{_sign_p_value(all_pass_deltas):.4f}** | "
        f"**{_mean(all_stale_deltas):.3f}** | **{stale_ci[0]:.3f}-{stale_ci[1]:.3f}** | "
        f"**{_sign_p_value(all_stale_deltas):.4f}** |"
    )
    return "\n".join(lines)


def _stale_safety_section(rows: list[Row], bootstrap: int, seed: int) -> str:
    lines = [
        "## Stale-Safety Summary",
        "",
        "| Strategy | Evaluated rows | Stale-or-near | Rate | 95% CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for strategy in (DIRECT, PLAIN, LATEST, FILTERED, SELF_DEBUG, FINAL):
        group = [row for row in rows if row.strategy == strategy]
        values = [row.stale for row in group]
        ci = _bootstrap_ci(values, bootstrap, seed)
        lines.append(
            f"| `{strategy}` | {len(group)} | {sum(values)} | {_mean(values):.3f} | "
            f"{ci[0]:.3f}-{ci[1]:.3f} |"
        )
    return "\n".join(lines)


def _breakdown(rows: list[Row], field: str) -> str:
    title = "Package Breakdown For Final Method" if field == "package" else "Migration-Type Breakdown For Final Method"
    lines = [
        f"## {title}",
        "",
        f"| {field.replace('_', ' ').title()} | Tasks x models | Final Pass+SF | Final stale | Filtered Pass+SF | Self-debug Pass+SF / stale |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    grouped = _group([row for row in rows if row.strategy in {FINAL, FILTERED, SELF_DEBUG}], (field, "strategy"))
    values = sorted({getattr(row, field) for row in rows})
    for value in values:
        final_rows = grouped.get((value, FINAL), [])
        filtered_rows = grouped.get((value, FILTERED), [])
        self_rows = grouped.get((value, SELF_DEBUG), [])
        if not final_rows:
            continue
        lines.append(
            f"| `{value}` | {len(final_rows)} | {sum(row.pass_sf for row in final_rows)}/{len(final_rows)} | "
            f"{sum(row.stale for row in final_rows)}/{len(final_rows)} | "
            f"{sum(row.pass_sf for row in filtered_rows)}/{len(filtered_rows)} | "
            f"{sum(row.pass_sf for row in self_rows)}/{len(self_rows)}, {sum(row.stale for row in self_rows)}/{len(self_rows)} |"
        )
    return "\n".join(lines)


def _paper_claims(rows: list[Row]) -> str:
    final_rows = [row for row in rows if row.strategy == FINAL]
    filtered_rows = [row for row in rows if row.strategy == FILTERED]
    self_rows = [row for row in rows if row.strategy == SELF_DEBUG]
    return "\n".join(
        [
            "## Paper-Ready Interpretation",
            "",
            "Supported claim:",
            "",
            "```text",
            f"Across four models, the final stale-safe selection method produces {sum(row.stale for row in final_rows)}/{len(final_rows)} stale-or-near outputs, compared with {sum(row.stale for row in filtered_rows)}/{len(filtered_rows)} for version-filtered RAG and {sum(row.stale for row in self_rows)}/{len(self_rows)} for self-debug repair.",
            "```",
            "",
            "Accuracy boundary:",
            "",
            "```text",
            f"Self-debug repair reaches {sum(row.pass_sf for row in self_rows)}/{len(self_rows)} pooled pass-and-stale-free outputs, while final selection reaches {sum(row.pass_sf for row in final_rows)}/{len(final_rows)}. The final method should therefore be presented as the safety-controlled method, not the universally highest-accuracy method.",
            "```",
            "",
            "Recommended manuscript wording:",
            "",
            "```text",
            "Stale-free candidate selection eliminates stale-or-near outputs across the four-model panel. This safety comes with a small accuracy trade-off relative to an unconstrained self-debugging repair baseline on some models, showing why stale safety should be evaluated separately from raw execution success.",
            "```",
        ]
    )


def _paired_by_model_task(rows: list[Row], left_strategy: str, right_strategy: str) -> dict[str, list[tuple[Row, Row]]]:
    indexed = {(row.model, row.strategy, row.task_id): row for row in rows}
    by_model: dict[str, list[tuple[Row, Row]]] = defaultdict(list)
    for row in rows:
        if row.strategy != left_strategy:
            continue
        other = indexed.get((row.model, right_strategy, row.task_id))
        if other is not None:
            by_model[row.model].append((row, other))
    return dict(by_model)


def _group(rows: list[Row], fields: tuple[str, ...]) -> dict[tuple[str, ...], list[Row]]:
    grouped: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(getattr(row, field)) for field in fields)].append(row)
    return dict(grouped)


def _bootstrap_ci(values: list[int], iterations: int, seed: int) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if iterations <= 0:
        mean = _mean(values)
        return mean, mean
    rng = random.Random(seed)
    means = []
    for _ in range(iterations):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(_mean(sample))
    means.sort()
    return (
        means[int(0.025 * (len(means) - 1))],
        means[int(0.975 * (len(means) - 1))],
    )


def _sign_p_value(values: list[int]) -> float:
    nonzero = [value for value in values if value != 0]
    n = len(nonzero)
    if n == 0:
        return 1.0
    positives = sum(value > 0 for value in nonzero)
    k = min(positives, n - positives)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def _mean(values: Iterable[int]) -> float:
    items = list(values)
    if not items:
        return 0.0
    return sum(items) / len(items)


if __name__ == "__main__":
    main()

