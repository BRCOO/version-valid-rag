from __future__ import annotations

from dataclasses import dataclass

from .models import EvidenceChunk, Task
from .versioning import VersionConstraint


@dataclass(frozen=True)
class Conflict:
    kind: str
    chunk_id: str
    message: str


def detect_conflicts(task: Task, chunks: list[EvidenceChunk]) -> list[Conflict]:
    """Detect stale, deprecated, and forbidden-symbol evidence for a task."""

    conflicts: list[Conflict] = []
    forbidden = {symbol.lower() for symbol in task.forbidden_symbols}
    for chunk in chunks:
        try:
            compatible = VersionConstraint(chunk.version_range).matches(task.target_version)
        except ValueError:
            compatible = False
        if not compatible:
            conflicts.append(
                Conflict(
                    kind="version-incompatible",
                    chunk_id=chunk.chunk_id,
                    message=f"{chunk.version_range} does not match target {task.target_version}",
                )
            )
        if chunk.deprecated:
            conflicts.append(
                Conflict(
                    kind="deprecated",
                    chunk_id=chunk.chunk_id,
                    message="chunk is marked deprecated",
                )
            )
        bad_symbols = forbidden.intersection(symbol.lower() for symbol in chunk.symbols)
        if bad_symbols:
            conflicts.append(
                Conflict(
                    kind="forbidden-symbol",
                    chunk_id=chunk.chunk_id,
                    message=f"chunk mentions forbidden symbols: {', '.join(sorted(bad_symbols))}",
                )
            )
    return conflicts

