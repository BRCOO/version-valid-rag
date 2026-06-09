from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RuntimeEnvironment:
    env_id: str
    package: str
    version: str
    python_executable: str
    notes: str = ""


def load_environments(path: str | Path) -> list[RuntimeEnvironment]:
    rows = _load_json(path)
    return [
        RuntimeEnvironment(
            env_id=row["env_id"],
            package=row["package"],
            version=row["version"],
            python_executable=row["python_executable"],
            notes=row.get("notes", ""),
        )
        for row in rows
    ]


def find_environment(
    environments: list[RuntimeEnvironment],
    package: str,
    target_version: str,
) -> RuntimeEnvironment | None:
    for environment in environments:
        if environment.package == package and environment.version == target_version:
            return environment
    return None


def _load_json(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data
