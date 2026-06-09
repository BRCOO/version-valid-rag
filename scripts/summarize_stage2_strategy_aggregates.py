from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


FINAL_STRATEGY = "version-filtered-rag-classified-repair-select-llm"


@dataclass(frozen=True)
class Row:
    model: str
    strategy: str
    task_id: str
    pass_and_stale_free: bool
    stale_or_near: bool


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Stage2 model-panel traces by strategy.")
    parser.add_argument("traces", nargs="+")
    parser.add_argument("--out", default=None)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rows = _dedupe(list(_load_rows(args.traces)))
    text = "\n\n".join(
        [
            "# Stage2 Strategy Aggregates",
            _strategy_table(rows, args.bootstrap, args.seed),
            _paired_delta_table(rows, args.bootstrap, args.seed),
        ]
    )
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)


def _load_rows(paths: list[str]) -> Iterable[Row]:
    for raw_path in paths:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                response = item.get("response") or {}
                model = str(response.get("model") or _model_from_path(path))
                yield Row(
                    model=model,
                    strategy=str(item["strategy"]),
                    task_id=str(item["task_id"]),
                    pass_and_stale_free=bool(item.get("pass_and_stale_free", False)),
                    stale_or_near=bool(item.get("stale_or_near_api_used", False)),
                )


def _dedupe(rows: list[Row]) -> list[Row]:
    deduped: dict[tuple[str, str, str], Row] = {}
    for row in rows:
        deduped[(row.model, row.strategy, row.task_id)] = row
    return list(deduped.values())


def _strategy_table(rows: list[Row], bootstrap: int, seed: int) -> str:
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[row.strategy].append(row)
    lines = [
        "## Aggregate By Strategy",
        "",
        "| Strategy | Rows | Pass+SF | Pass+SF 95% CI | Stale-or-near |",
        "|---|---:|---:|---:|---:|",
    ]
    for strategy, group in sorted(groups.items()):
        values = [int(row.pass_and_stale_free) for row in group]
        ci = _bootstrap_ci(values, bootstrap, seed)
        stale = sum(row.stale_or_near for row in group)
        lines.append(
            f"| `{strategy}` | {len(group)} | {sum(values)}/{len(group)} ({_mean(values):.3f}) | "
            f"{ci[0]:.3f}-{ci[1]:.3f} | {stale}/{len(group)} ({stale / len(group):.3f}) |"
        )
    return "\n".join(lines)


def _paired_delta_table(rows: list[Row], bootstrap: int, seed: int) -> str:
    by_key = {(row.model, row.strategy, row.task_id): row for row in rows}
    strategies = sorted({row.strategy for row in rows if row.strategy != FINAL_STRATEGY})
    model_task_ids = sorted({(row.model, row.task_id) for row in rows})
    lines = [
        "## Aggregate Paired Deltas Against Final Method",
        "",
        "| Baseline | Shared pairs | Final - baseline Pass+SF | 95% CI | Final - baseline stale |",
        "|---|---:|---:|---:|---:|",
    ]
    for strategy in strategies:
        sf_deltas: list[int] = []
        stale_deltas: list[int] = []
        for model, task_id in model_task_ids:
            final = by_key.get((model, FINAL_STRATEGY, task_id))
            baseline = by_key.get((model, strategy, task_id))
            if final is None or baseline is None:
                continue
            sf_deltas.append(int(final.pass_and_stale_free) - int(baseline.pass_and_stale_free))
            stale_deltas.append(int(final.stale_or_near) - int(baseline.stale_or_near))
        ci = _bootstrap_ci(sf_deltas, bootstrap, seed)
        lines.append(
            f"| `{strategy}` | {len(sf_deltas)} | {_mean(sf_deltas):.3f} | "
            f"{ci[0]:.3f}-{ci[1]:.3f} | {_mean(stale_deltas):.3f} |"
        )
    return "\n".join(lines)


def _model_from_path(path: Path) -> str:
    name = path.stem
    marker = "openrouter_"
    suffix = "_stage2_150_panel"
    if marker in name:
        return name.split(marker, 1)[1].removesuffix(suffix)
    return name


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
    return means[int(0.025 * (len(means) - 1))], means[int(0.975 * (len(means) - 1))]


def _mean(values: Iterable[int]) -> float:
    items = list(values)
    if not items:
        return 0.0
    return sum(items) / len(items)


if __name__ == "__main__":
    main()
