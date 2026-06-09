from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from annotate_internal_provenance import annotate_task
except ModuleNotFoundError:  # pragma: no cover - used when imported as scripts.*
    from scripts.annotate_internal_provenance import annotate_task


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "version_rag"


PYDANTIC_V2_MIGRATION = {
    "source_type": "official_migration_guide",
    "source_reference": "Pydantic 2.5 migration guide",
    "source_url": "https://docs.pydantic.dev/2.5/migration/",
    "source_version": "2.5",
}

SQLALCHEMY_V2_MIGRATION = {
    "source_type": "official_migration_guide",
    "source_reference": "SQLAlchemy 2.0 major migration guide",
    "source_url": "https://docs.sqlalchemy.org/20/changelog/migration_20.html",
    "source_version": "2.0",
}

SQLALCHEMY_ORM_DOCS = {
    "source_type": "official_docs",
    "source_reference": "SQLAlchemy 2.0 ORM documentation",
    "source_url": "https://docs.sqlalchemy.org/en/20/orm/",
    "source_version": "2.0",
}

SQLALCHEMY_CORE_DOCS = {
    "source_type": "official_docs",
    "source_reference": "SQLAlchemy 2.0 Core documentation",
    "source_url": "https://docs.sqlalchemy.org/en/20/core/",
    "source_version": "2.0",
}


EXTERNAL_PROVENANCE_BY_TASK: dict[str, dict[str, str]] = {
    # Pydantic v1 -> v2 API migration tasks.
    "pydantic-v2-dump": PYDANTIC_V2_MIGRATION,
    "pydantic-v2-validator": PYDANTIC_V2_MIGRATION,
    "pydantic-v2-config": PYDANTIC_V2_MIGRATION,
    "pydantic-v2-validate": PYDANTIC_V2_MIGRATION,
    "pydantic-v2-json": PYDANTIC_V2_MIGRATION,
    "pydantic-v2-copy": PYDANTIC_V2_MIGRATION,
    "pydantic-v2-schema": PYDANTIC_V2_MIGRATION,
    "pydantic-v2-validate-json": PYDANTIC_V2_MIGRATION,
    "pydantic-v2-root-model": PYDANTIC_V2_MIGRATION,
    "pydantic-v2-type-adapter": PYDANTIC_V2_MIGRATION,
    "pydantic-v2-model-validator": PYDANTIC_V2_MIGRATION,
    "pydantic-v2-field-serializer": PYDANTIC_V2_MIGRATION,
    "pydantic-v2-populate-by-name": PYDANTIC_V2_MIGRATION,
    "pydantic-v2-validate-call": PYDANTIC_V2_MIGRATION,
    # SQLAlchemy 1.4/legacy style -> 2.0 style tasks.
    "sqlalchemy-v2-select-execute": SQLALCHEMY_V2_MIGRATION,
    "sqlalchemy-v2-declarative-base": SQLALCHEMY_ORM_DOCS,
    "sqlalchemy-v2-mapped-column": SQLALCHEMY_ORM_DOCS,
    "sqlalchemy-v2-text-execute": SQLALCHEMY_V2_MIGRATION,
    "sqlalchemy-v2-engine-begin": SQLALCHEMY_V2_MIGRATION,
    "sqlalchemy-v2-session-get": SQLALCHEMY_V2_MIGRATION,
    "sqlalchemy-v2-result-scalar-one": SQLALCHEMY_CORE_DOCS,
    "sqlalchemy-v2-session-begin": SQLALCHEMY_V2_MIGRATION,
    "sqlalchemy-v2-row-mapping": SQLALCHEMY_CORE_DOCS,
    "sqlalchemy-v2-insert-returning": SQLALCHEMY_CORE_DOCS,
    "sqlalchemy-v2-session-scalars": SQLALCHEMY_ORM_DOCS,
    "sqlalchemy-v2-annotated-optional": SQLALCHEMY_ORM_DOCS,
    "sqlalchemy-v2-url-create": SQLALCHEMY_CORE_DOCS,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add official external provenance metadata to selected curated tasks."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        default=[str(path) for path in sorted(DATA_DIR.glob("tasks*.jsonl"))],
        help="Task JSONL files to update.",
    )
    args = parser.parse_args()

    for raw_path in args.paths:
        path = Path(raw_path)
        rows = _load_jsonl(path)
        updated_count = 0
        updated_rows = []
        for row in rows:
            updated = annotate_external_provenance(annotate_task(row))
            if updated != row:
                updated_count += 1
            updated_rows.append(updated)
        _write_jsonl(path, updated_rows)
        print(f"updated {path}: {updated_count}/{len(updated_rows)} tasks")


def annotate_external_provenance(row: dict[str, Any]) -> dict[str, Any]:
    task_id = str(row.get("task_id", ""))
    source = EXTERNAL_PROVENANCE_BY_TASK.get(task_id)
    if source is None:
        return row

    updated = dict(row)
    metadata = dict(updated.get("metadata") or {})
    metadata.update(source)
    source_reference = source["source_reference"]
    source_url = source["source_url"]
    metadata.setdefault("construction_type", _construction_type(str(metadata.get("migration_type", ""))))
    metadata.setdefault("oracle_policy", _oracle_policy(str(metadata.get("migration_type", ""))))
    metadata["provenance_notes"] = (
        f"Externally annotated from {source_reference}; see {source_url}. "
        "Original benchmark item was manually curated, with expected/stale API contrast "
        "checked against this official source."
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
