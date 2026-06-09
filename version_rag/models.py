from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvidenceChunk:
    """A version-tagged documentation or example chunk."""

    chunk_id: str
    package: str
    version_range: str
    symbols: tuple[str, ...]
    text: str
    source: str
    deprecated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Task:
    """A version-sensitive coding task."""

    task_id: str
    package: str
    target_version: str
    query: str
    expected_symbols: tuple[str, ...]
    forbidden_symbols: tuple[str, ...] = ()
    oracle: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalResult:
    """A scored retrieval result after optional version-aware reranking."""

    chunk: EvidenceChunk
    lexical_score: float
    version_score: float
    final_score: float
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class ValidationCase:
    """Executable snippets for a version-sensitive task."""

    task_id: str
    package: str
    target_version: str
    compatible_code: str
    stale_code: str
    notes: str = ""
