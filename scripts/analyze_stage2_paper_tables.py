from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


FINAL_STRATEGY = "version-filtered-rag-classified-repair-select-llm"
SELF_DEBUG_STRATEGY = "version-filtered-rag-self-debug-repair-llm"


@dataclass(frozen=True)
class TaskMeta:
    task_id: str
    package: str
    migration_type: str
    source_type: str
    construction_type: str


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
    selected_candidate: str


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build paper-facing Stage2 breakdown tables from task metadata and LLM traces."
    )
    parser.add_argument("--tasks", default="data/version_rag/tasks.stage2-150.jsonl")
    parser.add_argument("traces", nargs="+", help="Trace JSONL paths or glob patterns.")
    parser.add_argument("--out", default=None, help="Optional Markdown output path.")
    args = parser.parse_args()

    tasks = _load_task_meta(Path(args.tasks))
    rows = _dedupe_trace_rows(list(_load_trace_rows(_expand_paths(args.traces))))
    missing = sorted({row.task_id for row in rows} - set(tasks))
    if missing:
        raise SystemExit(f"Trace rows reference {len(missing)} unknown tasks, first: {missing[:5]}")

    text = "\n\n".join(
        [
            "# Stage2 Paper-Facing Breakdown",
            _benchmark_summary(tasks),
            _strategy_summary(rows),
            _model_summary(rows),
            _migration_breakdown(tasks, rows),
            _source_breakdown(tasks, rows),
            _package_breakdown(tasks, rows),
            _selection_behavior(rows),
            _remaining_failures(tasks, rows),
            _paper_takeaways(),
        ]
    )

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)


def _load_task_meta(path: Path) -> dict[str, TaskMeta]:
    tasks: dict[str, TaskMeta] = {}
    for item in _read_jsonl(path):
        metadata = item.get("metadata") or {}
        task_id = str(item["task_id"])
        tasks[task_id] = TaskMeta(
            task_id=task_id,
            package=str(item.get("package", "")),
            migration_type=str(metadata.get("migration_type", "missing")),
            source_type=str(metadata.get("source_type", "missing")),
            construction_type=str(metadata.get("construction_type", "missing")),
        )
    return tasks


def _load_trace_rows(paths: list[Path]) -> Iterable[TraceRow]:
    for path in paths:
        for item in _read_jsonl(path):
            response = item.get("response") or {}
            model = str(response.get("model") or _model_from_path(path))
            yield TraceRow(
                model=model,
                strategy=str(item["strategy"]),
                task_id=str(item["task_id"]),
                package=str(item.get("package", "")),
                passed=bool(item.get("passed", False)),
                stale_or_near=bool(item.get("stale_or_near_api_used", False)),
                pass_and_stale_free=bool(item.get("pass_and_stale_free", False)),
                repair_attempted=bool(item.get("repair_attempted", False)),
                selected_candidate=str(item.get("selected_candidate", "")),
            )


def _benchmark_summary(tasks: dict[str, TaskMeta]) -> str:
    packages = Counter(task.package for task in tasks.values())
    migration_types = Counter(task.migration_type for task in tasks.values())
    source_types = Counter(task.source_type for task in tasks.values())
    external = sum(1 for task in tasks.values() if task.source_type != "internal_curated")
    lines = [
        "## Benchmark Summary",
        "",
        f"- Tasks: {len(tasks)}",
        f"- Packages: {len(packages)}",
        f"- External provenance: {external}/{len(tasks)} ({_pct(external, len(tasks))})",
        f"- Largest package share: {packages.most_common(1)[0][0]} "
        f"{packages.most_common(1)[0][1]}/{len(tasks)} ({_pct(packages.most_common(1)[0][1], len(tasks))})",
        "",
        "| Migration type | Tasks |",
        "|---|---:|",
    ]
    for migration_type, count in sorted(migration_types.items()):
        lines.append(f"| `{migration_type}` | {count} |")
    lines.extend(["", "| Source type | Tasks |", "|---|---:|"])
    for source_type, count in sorted(source_types.items()):
        lines.append(f"| `{source_type}` | {count} |")
    return "\n".join(lines)


def _strategy_summary(rows: list[TraceRow]) -> str:
    groups = _group(rows, lambda row: row.strategy)
    lines = [
        "## Main Strategy Summary",
        "",
        "| Strategy | Rows | Pass+SF | Stale-or-near |",
        "|---|---:|---:|---:|",
    ]
    for strategy, group in sorted(groups.items()):
        lines.append(
            f"| `{strategy}` | {len(group)} | "
            f"{_sum_attr(group, 'pass_and_stale_free')}/{len(group)} "
            f"({_pct(_sum_attr(group, 'pass_and_stale_free'), len(group))}) | "
            f"{_sum_attr(group, 'stale_or_near')}/{len(group)} "
            f"({_pct(_sum_attr(group, 'stale_or_near'), len(group))}) |"
        )
    return "\n".join(lines)


def _model_summary(rows: list[TraceRow]) -> str:
    final_rows = [row for row in rows if row.strategy == FINAL_STRATEGY]
    groups = _group(final_rows, lambda row: row.model)
    lines = [
        "## Final Method By Model",
        "",
        "| Model | Tasks | Pass+SF | Stale-or-near | Repair attempted |",
        "|---|---:|---:|---:|---:|",
    ]
    for model, group in sorted(groups.items()):
        lines.append(
            f"| `{model}` | {len(group)} | "
            f"{_sum_attr(group, 'pass_and_stale_free')}/{len(group)} "
            f"({_pct(_sum_attr(group, 'pass_and_stale_free'), len(group))}) | "
            f"{_sum_attr(group, 'stale_or_near')}/{len(group)} | "
            f"{_sum_attr(group, 'repair_attempted')}/{len(group)} |"
        )
    return "\n".join(lines)


def _migration_breakdown(tasks: dict[str, TaskMeta], rows: list[TraceRow]) -> str:
    selected = {FINAL_STRATEGY, SELF_DEBUG_STRATEGY, "version-filtered-rag-llm", "direct-llm"}
    groups: dict[tuple[str, str], list[TraceRow]] = defaultdict(list)
    for row in rows:
        if row.strategy in selected:
            groups[(tasks[row.task_id].migration_type, row.strategy)].append(row)

    lines = [
        "## Migration-Type Breakdown",
        "",
        "Rows are model-task evaluations. `Final` is the stale-safe candidate-selection method.",
        "",
        "| Migration type | Strategy | Rows | Pass+SF | Stale-or-near |",
        "|---|---|---:|---:|---:|",
    ]
    order = ["direct-llm", "version-filtered-rag-llm", SELF_DEBUG_STRATEGY, FINAL_STRATEGY]
    for migration_type in sorted({task.migration_type for task in tasks.values()}):
        for strategy in order:
            group = groups.get((migration_type, strategy), [])
            if not group:
                continue
            lines.append(
                f"| `{migration_type}` | `{_short_strategy(strategy)}` | {len(group)} | "
                f"{_sum_attr(group, 'pass_and_stale_free')}/{len(group)} "
                f"({_pct(_sum_attr(group, 'pass_and_stale_free'), len(group))}) | "
                f"{_sum_attr(group, 'stale_or_near')}/{len(group)} |"
            )
    return "\n".join(lines)


def _source_breakdown(tasks: dict[str, TaskMeta], rows: list[TraceRow]) -> str:
    final_rows = [row for row in rows if row.strategy == FINAL_STRATEGY]
    groups = _group(final_rows, lambda row: tasks[row.task_id].source_type)
    lines = [
        "## Final Method By Source Type",
        "",
        "| Source type | Rows | Pass+SF | Stale-or-near |",
        "|---|---:|---:|---:|",
    ]
    for source_type, group in sorted(groups.items()):
        lines.append(
            f"| `{source_type}` | {len(group)} | "
            f"{_sum_attr(group, 'pass_and_stale_free')}/{len(group)} "
            f"({_pct(_sum_attr(group, 'pass_and_stale_free'), len(group))}) | "
            f"{_sum_attr(group, 'stale_or_near')}/{len(group)} |"
        )

    external_group = [row for row in final_rows if tasks[row.task_id].source_type != "internal_curated"]
    internal_group = [row for row in final_rows if tasks[row.task_id].source_type == "internal_curated"]
    lines.extend(
        [
            "",
            "| Provenance group | Rows | Pass+SF | Stale-or-near |",
            "|---|---:|---:|---:|",
            _compact_group_line("external", external_group),
            _compact_group_line("internal_curated", internal_group),
        ]
    )
    return "\n".join(lines)


def _package_breakdown(tasks: dict[str, TaskMeta], rows: list[TraceRow]) -> str:
    final_rows = [row for row in rows if row.strategy == FINAL_STRATEGY]
    groups = _group(final_rows, lambda row: tasks[row.task_id].package)
    lines = [
        "## Final Method By Package",
        "",
        "| Package | Rows | Pass+SF | Stale-or-near |",
        "|---|---:|---:|---:|",
    ]
    for package, group in sorted(groups.items()):
        lines.append(
            f"| `{package}` | {len(group)} | "
            f"{_sum_attr(group, 'pass_and_stale_free')}/{len(group)} "
            f"({_pct(_sum_attr(group, 'pass_and_stale_free'), len(group))}) | "
            f"{_sum_attr(group, 'stale_or_near')}/{len(group)} |"
        )
    return "\n".join(lines)


def _selection_behavior(rows: list[TraceRow]) -> str:
    final_rows = [row for row in rows if row.strategy == FINAL_STRATEGY]
    selected = Counter(row.selected_candidate or "missing" for row in final_rows)
    lines = [
        "## Final-Method Selection Behavior",
        "",
        "| Selected candidate | Rows | Pass+SF | Stale-or-near |",
        "|---|---:|---:|---:|",
    ]
    for candidate, _ in sorted(selected.items()):
        group = [row for row in final_rows if (row.selected_candidate or "missing") == candidate]
        lines.append(
            f"| `{candidate}` | {len(group)} | "
            f"{_sum_attr(group, 'pass_and_stale_free')}/{len(group)} | "
            f"{_sum_attr(group, 'stale_or_near')}/{len(group)} |"
        )
    return "\n".join(lines)


def _remaining_failures(tasks: dict[str, TaskMeta], rows: list[TraceRow]) -> str:
    failures = [row for row in rows if row.strategy == FINAL_STRATEGY and not row.pass_and_stale_free]
    by_package = Counter(tasks[row.task_id].package for row in failures)
    by_migration = Counter(tasks[row.task_id].migration_type for row in failures)
    by_model = Counter(row.model for row in failures)
    lines = [
        "## Remaining Final-Method Failures",
        "",
        f"Final method failures: {len(failures)}/{sum(1 for row in rows if row.strategy == FINAL_STRATEGY)}.",
        "",
        "| Package | Failures |",
        "|---|---:|",
    ]
    for package, count in sorted(by_package.items()):
        lines.append(f"| `{package}` | {count} |")
    lines.extend(["", "| Migration type | Failures |", "|---|---:|"])
    for migration_type, count in sorted(by_migration.items()):
        lines.append(f"| `{migration_type}` | {count} |")
    lines.extend(["", "| Model | Failures |", "|---|---:|"])
    for model, count in sorted(by_model.items()):
        lines.append(f"| `{model}` | {count} |")
    lines.extend(
        [
            "",
            "Interpretation: these are stale-free execution failures under the detector, not accepted stale API outputs.",
        ]
    )
    return "\n".join(lines)


def _paper_takeaways() -> str:
    return "\n".join(
        [
            "## Paper-Facing Takeaways",
            "",
            "1. The main result should be phrased as detector-relative stale safety with competitive executable correctness.",
            "2. Self-debug repair remains the strongest raw Pass+SF baseline, so the final method should not be described as universally most accurate.",
            "3. DocPrompting-style and oracle-current-doc retrieval still leave stale outputs, so the paper should argue that documentation grounding alone is not sufficient.",
            "4. The migration-type table supports a benchmark-paper component: the method is evaluated across removed APIs, deprecated shims, semantic changes, package splits, client migrations, and cross-library migrations.",
            "5. The source-type table separates internally curated and externally sourced tasks, which is important for reviewer trust.",
        ]
    )


def _compact_group_line(label: str, group: list[TraceRow]) -> str:
    return (
        f"| `{label}` | {len(group)} | "
        f"{_sum_attr(group, 'pass_and_stale_free')}/{len(group)} "
        f"({_pct(_sum_attr(group, 'pass_and_stale_free'), len(group))}) | "
        f"{_sum_attr(group, 'stale_or_near')}/{len(group)} |"
    )


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc


def _expand_paths(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(Path().glob(pattern)) if any(ch in pattern for ch in "*?[]") else [Path(pattern)]
        paths.extend(path for path in matches if path.exists())
    return paths


def _dedupe_trace_rows(rows: list[TraceRow]) -> list[TraceRow]:
    deduped: dict[tuple[str, str, str], TraceRow] = {}
    for row in rows:
        deduped[(row.model, row.strategy, row.task_id)] = row
    return list(deduped.values())


def _model_from_path(path: Path) -> str:
    name = path.stem
    marker = "openrouter_"
    suffix = "_stage2_150_panel"
    if marker in name:
        return name.split(marker, 1)[1].removesuffix(suffix)
    return name


def _group(rows: Iterable[TraceRow], key_fn) -> dict[str, list[TraceRow]]:
    grouped: dict[str, list[TraceRow]] = defaultdict(list)
    for row in rows:
        grouped[str(key_fn(row))].append(row)
    return dict(grouped)


def _sum_attr(rows: list[TraceRow], attr: str) -> int:
    return sum(1 for row in rows if bool(getattr(row, attr)))


def _pct(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "0.0%"
    return f"{100 * numerator / denominator:.1f}%"


def _short_strategy(strategy: str) -> str:
    names = {
        "direct-llm": "direct",
        "version-filtered-rag-llm": "filtered",
        SELF_DEBUG_STRATEGY: "self-debug",
        FINAL_STRATEGY: "final",
    }
    return names.get(strategy, strategy)


if __name__ == "__main__":
    main()
