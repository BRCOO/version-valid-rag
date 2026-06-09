from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ALLOWED_SOURCE_TYPES = {
    "official_migration_guide",
    "release_notes",
    "changelog",
    "official_docs",
    "github_issue",
    "github_pr",
    "stack_overflow",
    "internal_curated",
}

EXTERNAL_SOURCE_TYPES = ALLOWED_SOURCE_TYPES - {"internal_curated"}

REQUIRED_TASK_METADATA = ("migration_type", "migration_tags")
STRICT_SOURCE_METADATA = (
    "source_type",
    "source_reference",
    "source_url",
    "source_version",
    "construction_type",
    "oracle_policy",
    "provenance_notes",
)


@dataclass
class AuditResult:
    task_count: int
    package_counts: Counter[str] = field(default_factory=Counter)
    migration_counts: Counter[str] = field(default_factory=Counter)
    source_counts: Counter[str] = field(default_factory=Counter)
    external_count: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def external_rate(self) -> float:
        if self.task_count == 0:
            return 0.0
        return self.external_count / self.task_count

    @property
    def ok(self) -> bool:
        return not self.errors


def audit_benchmark_metadata(
    *,
    tasks_path: Path,
    cases_path: Path,
    strict_source_metadata: bool = False,
    min_external_rate: float | None = None,
    max_package_share: float | None = None,
) -> AuditResult:
    tasks = _load_jsonl(tasks_path)
    cases = _load_jsonl(cases_path)
    result = AuditResult(task_count=len(tasks))

    task_ids = [str(row.get("task_id", "")) for row in tasks]
    case_by_id = _index_by_id(cases, "task_id", result, "validation case")
    _record_duplicates(task_ids, result, "task")

    for row in tasks:
        task_id = str(row.get("task_id", ""))
        package = str(row.get("package", ""))
        metadata = row.get("metadata", {})
        if not isinstance(metadata, dict):
            result.errors.append(f"{task_id}: metadata must be an object")
            metadata = {}

        result.package_counts[package] += 1
        result.migration_counts[str(metadata.get("migration_type", "missing"))] += 1

        for field_name in ("task_id", "package", "target_version", "query"):
            if not row.get(field_name):
                result.errors.append(f"{task_id}: missing required field {field_name}")
        for field_name in ("expected_symbols", "forbidden_symbols"):
            if not isinstance(row.get(field_name), list):
                result.errors.append(f"{task_id}: {field_name} must be a list")
        for field_name in REQUIRED_TASK_METADATA:
            if field_name not in metadata:
                result.errors.append(f"{task_id}: missing metadata.{field_name}")

        case = case_by_id.get(task_id)
        if case is None:
            result.errors.append(f"{task_id}: missing validation case")
        else:
            _check_case_alignment(row, case, result)

        source_type = metadata.get("source_type")
        if source_type is None:
            result.source_counts["missing"] += 1
            result.warnings.append(f"{task_id}: missing source provenance metadata")
            if strict_source_metadata:
                result.errors.append(f"{task_id}: missing metadata.source_type")
            continue

        source_type = str(source_type)
        result.source_counts[source_type] += 1
        if source_type not in ALLOWED_SOURCE_TYPES:
            result.errors.append(f"{task_id}: unsupported source_type {source_type!r}")
        if source_type in EXTERNAL_SOURCE_TYPES:
            result.external_count += 1

        missing_strict = [name for name in STRICT_SOURCE_METADATA if not metadata.get(name)]
        if strict_source_metadata and missing_strict:
            result.errors.append(
                f"{task_id}: missing strict provenance fields {', '.join(missing_strict)}"
            )

    if min_external_rate is not None and result.external_rate < min_external_rate:
        result.errors.append(
            "external provenance rate "
            f"{result.external_rate:.3f} is below required {min_external_rate:.3f}"
        )

    if max_package_share is not None and result.task_count:
        for package, count in result.package_counts.items():
            share = count / result.task_count
            if share > max_package_share:
                result.errors.append(
                    f"package {package!r} share {share:.3f} exceeds {max_package_share:.3f}"
                )

    return result


def format_audit(result: AuditResult) -> str:
    lines = [
        f"Tasks: {result.task_count}",
        "Packages:",
    ]
    for key, value in sorted(result.package_counts.items()):
        lines.append(f"  {key}: {value}")
    lines.append("Migration types:")
    for key, value in sorted(result.migration_counts.items()):
        lines.append(f"  {key}: {value}")
    lines.append("Source types:")
    for key, value in sorted(result.source_counts.items()):
        lines.append(f"  {key}: {value}")
    lines.append(
        f"External provenance: {result.external_count}/{result.task_count} "
        f"({result.external_rate:.1%})"
    )
    if result.warnings:
        lines.append("Warnings:")
        for warning in result.warnings[:20]:
            lines.append(f"  - {warning}")
        if len(result.warnings) > 20:
            lines.append(f"  - ... {len(result.warnings) - 20} more warnings")
    if result.errors:
        lines.append("Errors:")
        for error in result.errors[:50]:
            lines.append(f"  - {error}")
        if len(result.errors) > 50:
            lines.append(f"  - ... {len(result.errors) - 50} more errors")
    lines.append(f"Status: {'PASS' if result.ok else 'FAIL'}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit benchmark task provenance metadata.")
    parser.add_argument(
        "--tasks",
        default="data/version_rag/tasks.hard029.jsonl",
        help="Task JSONL file to audit.",
    )
    parser.add_argument(
        "--cases",
        default="data/version_rag/validation_cases.real.jsonl",
        help="Validation-case JSONL file.",
    )
    parser.add_argument(
        "--strict-source-metadata",
        action="store_true",
        help="Require source provenance metadata on every task.",
    )
    parser.add_argument(
        "--min-external-rate",
        type=float,
        default=None,
        help="Minimum fraction of tasks with external provenance.",
    )
    parser.add_argument(
        "--max-package-share",
        type=float,
        default=None,
        help="Maximum allowed fraction of tasks from any single package.",
    )
    args = parser.parse_args()

    result = audit_benchmark_metadata(
        tasks_path=Path(args.tasks),
        cases_path=Path(args.cases),
        strict_source_metadata=args.strict_source_metadata,
        min_external_rate=args.min_external_rate,
        max_package_share=args.max_package_share,
    )
    print(format_audit(result))
    raise SystemExit(0 if result.ok else 1)


def _check_case_alignment(task: dict[str, Any], case: dict[str, Any], result: AuditResult) -> None:
    task_id = str(task.get("task_id", ""))
    for field_name in ("package", "target_version"):
        if str(task.get(field_name, "")) != str(case.get(field_name, "")):
            result.errors.append(f"{task_id}: validation case {field_name} does not match task")
    for field_name in ("compatible_code", "stale_code"):
        if not case.get(field_name):
            result.errors.append(f"{task_id}: validation case missing {field_name}")


def _index_by_id(
    rows: list[dict[str, Any]],
    field_name: str,
    result: AuditResult,
    label: str,
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        row_id = str(row.get(field_name, ""))
        if row_id in index:
            result.errors.append(f"duplicate {label} id: {row_id}")
        index[row_id] = row
    return index


def _record_duplicates(values: list[str], result: AuditResult, label: str) -> None:
    counts = Counter(values)
    for value, count in counts.items():
        if count > 1:
            result.errors.append(f"duplicate {label} id: {value}")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


if __name__ == "__main__":
    main()
