from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import EvidenceChunk, Task, ValidationCase


def load_chunks(path: str | Path) -> list[EvidenceChunk]:
    data = _load_jsonl(path)
    return [
        EvidenceChunk(
            chunk_id=item["chunk_id"],
            package=item["package"],
            version_range=item["version_range"],
            symbols=tuple(item.get("symbols", [])),
            text=item["text"],
            source=item.get("source", ""),
            deprecated=bool(item.get("deprecated", False)),
            metadata=item.get("metadata", {}),
        )
        for item in data
    ]


def load_tasks(path: str | Path) -> list[Task]:
    data = _load_jsonl(path)
    return [
        Task(
            task_id=item["task_id"],
            package=item["package"],
            target_version=item["target_version"],
            query=item["query"],
            expected_symbols=tuple(item.get("expected_symbols", [])),
            forbidden_symbols=tuple(item.get("forbidden_symbols", [])),
            oracle=item.get("oracle"),
            metadata=item.get("metadata", {}),
        )
        for item in data
    ]


def load_validation_cases(path: str | Path) -> list[ValidationCase]:
    data = _load_jsonl(path)
    return [
        ValidationCase(
            task_id=item["task_id"],
            package=item["package"],
            target_version=item["target_version"],
            compatible_code=item["compatible_code"],
            stale_code=item["stale_code"],
            notes=item.get("notes", ""),
        )
        for item in data
    ]


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows
