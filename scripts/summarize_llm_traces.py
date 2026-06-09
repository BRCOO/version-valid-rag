from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class TraceRow:
    model: str
    strategy: str
    task_id: str
    package: str
    passed: bool
    stale_or_near: bool
    pass_and_stale_free: bool
    repair_attempted: bool
    repair_success: bool
    total_tokens: int
    latency_ms: int


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize LLM JSONL traces into paper-ready Markdown tables.")
    parser.add_argument("traces", nargs="+", help="Trace JSONL paths or glob patterns.")
    parser.add_argument("--out", default=None, help="Optional Markdown output path.")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rows = _dedupe_rows(list(_load_rows(_expand_paths(args.traces))))
    if not rows:
        raise SystemExit("No trace rows loaded.")
    text = "\n\n".join(
        [
            "# LLM Trace Summary",
            _main_table(rows, args.bootstrap, args.seed),
            _package_table(rows),
            _paired_delta_table(rows, args.bootstrap, args.seed),
        ]
    )
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)


def _expand_paths(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(Path().glob(pattern)) if any(ch in pattern for ch in "*?[]") else [Path(pattern)]
        paths.extend(path for path in matches if path.exists())
    return paths


def _load_rows(paths: list[Path]) -> Iterable[TraceRow]:
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                response = item.get("response") or {}
                model = str(response.get("model") or _model_from_path(path))
                yield TraceRow(
                    model=model,
                    strategy=item["strategy"],
                    task_id=item["task_id"],
                    package=item.get("package", ""),
                    passed=bool(item.get("passed", False)),
                    stale_or_near=bool(item.get("stale_or_near_api_used", False)),
                    pass_and_stale_free=bool(item.get("pass_and_stale_free", False)),
                    repair_attempted=bool(item.get("repair_attempted", False)),
                    repair_success=bool(item.get("repair_success", False)),
                    total_tokens=int(item.get("total_tokens", 0) or 0),
                    latency_ms=int(item.get("latency_ms", 0) or 0),
                )


def _dedupe_rows(rows: list[TraceRow]) -> list[TraceRow]:
    deduped: dict[tuple[str, str, str], TraceRow] = {}
    for row in rows:
        deduped[(row.model, row.strategy, row.task_id)] = row
    return list(deduped.values())


def _model_from_path(path: Path) -> str:
    name = path.stem
    marker = "openrouter_"
    if marker in name:
        return name.split(marker, 1)[1].split("_hard029", 1)[0]
    return name


def _main_table(rows: list[TraceRow], bootstrap: int, seed: int) -> str:
    groups = _group(rows, ("model", "strategy"))
    lines = [
        "## Main Results",
        "",
        "| Model | Strategy | Tasks | Pass | Pass+SF | Pass+SF 95% CI | Stale-or-near | Repair | Avg tokens | Avg latency ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (model, strategy), group_rows in sorted(groups.items()):
        ci = _bootstrap_ci([int(row.pass_and_stale_free) for row in group_rows], bootstrap, seed)
        lines.append(
            "| {model} | `{strategy}` | {tasks} | {passed}/{tasks} | {sf}/{tasks} | "
            "{lo:.1f}-{hi:.1f}% | {stale}/{tasks} | {repair}/{tasks} | {tokens:.1f} | {latency:.0f} |".format(
                model=model,
                strategy=strategy,
                tasks=len(group_rows),
                passed=sum(row.passed for row in group_rows),
                sf=sum(row.pass_and_stale_free for row in group_rows),
                lo=100 * ci[0],
                hi=100 * ci[1],
                stale=sum(row.stale_or_near for row in group_rows),
                repair=sum(row.repair_attempted for row in group_rows),
                tokens=_mean(row.total_tokens for row in group_rows),
                latency=_mean(row.latency_ms for row in group_rows),
            )
        )
    return "\n".join(lines)


def _package_table(rows: list[TraceRow]) -> str:
    groups = _group(rows, ("model", "strategy", "package"))
    lines = [
        "## Package Breakdown",
        "",
        "| Model | Strategy | Package | Tasks | Pass+SF | Stale-or-near |",
        "|---|---|---|---:|---:|---:|",
    ]
    for (model, strategy, package), group_rows in sorted(groups.items()):
        lines.append(
            f"| {model} | `{strategy}` | `{package}` | {len(group_rows)} | "
            f"{sum(row.pass_and_stale_free for row in group_rows)}/{len(group_rows)} | "
            f"{sum(row.stale_or_near for row in group_rows)}/{len(group_rows)} |"
        )
    return "\n".join(lines)


def _paired_delta_table(rows: list[TraceRow], bootstrap: int, seed: int) -> str:
    by_model_strategy = _group(rows, ("model", "strategy"))
    strategies = sorted({row.strategy for row in rows})
    final_names = [name for name in strategies if "classified-repair-select" in name]
    if not final_names:
        return "## Paired Deltas\n\nNo final candidate-selection strategy found."
    final_strategy = final_names[0]
    lines = [
        "## Paired Deltas Against Final Method",
        "",
        "| Model | Baseline | Shared tasks | Final - baseline Pass+SF | 95% CI | Final - baseline stale |",
        "|---|---|---:|---:|---:|---:|",
    ]
    models = sorted({row.model for row in rows})
    for model in models:
        final_rows = {row.task_id: row for row in by_model_strategy.get((model, final_strategy), [])}
        for strategy in strategies:
            if strategy == final_strategy:
                continue
            baseline_rows = {row.task_id: row for row in by_model_strategy.get((model, strategy), [])}
            shared = sorted(set(final_rows).intersection(baseline_rows))
            if not shared:
                continue
            deltas = [
                int(final_rows[task_id].pass_and_stale_free) - int(baseline_rows[task_id].pass_and_stale_free)
                for task_id in shared
            ]
            stale_deltas = [
                int(final_rows[task_id].stale_or_near) - int(baseline_rows[task_id].stale_or_near)
                for task_id in shared
            ]
            ci = _bootstrap_ci(deltas, bootstrap, seed)
            lines.append(
                f"| {model} | `{strategy}` | {len(shared)} | {_mean(deltas):.3f} | "
                f"{ci[0]:.3f}-{ci[1]:.3f} | {_mean(stale_deltas):.3f} |"
            )
    return "\n".join(lines)


def _group(rows: list[TraceRow], fields: tuple[str, ...]) -> dict[tuple[str, ...], list[TraceRow]]:
    grouped: dict[tuple[str, ...], list[TraceRow]] = defaultdict(list)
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
    lo = means[int(0.025 * (len(means) - 1))]
    hi = means[int(0.975 * (len(means) - 1))]
    return lo, hi


def _mean(values: Iterable[int]) -> float:
    items = list(values)
    if not items:
        return 0.0
    return sum(items) / len(items)


if __name__ == "__main__":
    main()
