from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_TASK_FILES = (
    "data/version_rag/tasks.jsonl",
    "data/version_rag/tasks.hard023.jsonl",
    "data/version_rag/tasks.hard029.jsonl",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add retrospective internal provenance metadata to existing task JSONL files."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        default=list(DEFAULT_TASK_FILES),
        help="Task JSONL files to update.",
    )
    args = parser.parse_args()

    for raw_path in args.paths:
        path = Path(raw_path)
        rows = _load_jsonl(path)
        updated = [annotate_task(row) for row in rows]
        _write_jsonl(path, updated)
        print(f"updated {path}: {len(updated)} tasks")


def annotate_task(row: dict[str, Any]) -> dict[str, Any]:
    updated = dict(row)
    metadata = dict(updated.get("metadata") or {})
    migration_type = str(metadata.get("migration_type", "semantic_change"))
    target_version = str(updated.get("target_version", "unknown"))
    metadata.setdefault("source_type", "internal_curated")
    metadata.setdefault("source_reference", "pre-stage2 internally curated API migration benchmark")
    metadata.setdefault("source_url", "internal://version-rag/pre-stage2")
    metadata.setdefault("source_version", target_version)
    metadata.setdefault("construction_type", _construction_type(migration_type))
    metadata.setdefault("oracle_policy", _oracle_policy(migration_type))
    metadata.setdefault(
        "provenance_notes",
        "Retrospective internal label; task predates Stage 2 external source annotation.",
    )
    updated["metadata"] = metadata
    return updated


def _construction_type(migration_type: str) -> str:
    if migration_type in {"removed_api", "client_migration", "package_split", "cross_library"}:
        return "direct_migration"
    if migration_type == "deprecated_shim":
        return "negative_stale_contrast"
    return "semantic_preference"


def _oracle_policy(migration_type: str) -> str:
    if migration_type == "removed_api":
        return "runtime_failure"
    return "explicit_oracle_reject"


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


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


if __name__ == "__main__":
    main()
