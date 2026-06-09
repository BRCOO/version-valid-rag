from __future__ import annotations

import re
from dataclasses import dataclass
from functools import total_ordering


@total_ordering
@dataclass(frozen=True)
class Version:
    """Small semantic-version helper that handles common numeric versions."""

    parts: tuple[int, ...]

    @classmethod
    def parse(cls, value: str) -> "Version":
        nums = re.findall(r"\d+", value)
        if not nums:
            raise ValueError(f"Version has no numeric component: {value!r}")
        return cls(tuple(int(part) for part in nums[:4]))

    def _norm(self, width: int = 4) -> tuple[int, ...]:
        return self.parts + (0,) * (width - len(self.parts))

    def __lt__(self, other: "Version") -> bool:
        return self._norm() < other._norm()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return False
        return self._norm() == other._norm()


@dataclass(frozen=True)
class VersionConstraint:
    """A compact parser for constraints like >=1,<2 or ==2.5."""

    raw: str

    def matches(self, version: str) -> bool:
        target = Version.parse(version)
        raw = self.raw.strip()
        if raw in {"", "*", "any"}:
            return True

        for term in raw.split(","):
            term = term.strip()
            if not term:
                continue
            op, rhs = self._split(term)
            expected = Version.parse(rhs)
            if op == "==" and not target == expected:
                return False
            if op == "!=" and not target != expected:
                return False
            if op == ">=" and not target >= expected:
                return False
            if op == ">" and not target > expected:
                return False
            if op == "<=" and not target <= expected:
                return False
            if op == "<" and not target < expected:
                return False
        return True

    @staticmethod
    def _split(term: str) -> tuple[str, str]:
        for op in ("==", "!=", ">=", "<=", ">", "<"):
            if term.startswith(op):
                return op, term[len(op) :].strip()
        return "==", term


def version_compatibility_score(version_range: str, target_version: str) -> tuple[float, str]:
    """Return a simple score and reason for version compatibility."""

    try:
        matches = VersionConstraint(version_range).matches(target_version)
    except ValueError:
        return 0.0, "unparseable-version-range"
    if matches:
        return 1.0, "version-compatible"
    return -1.0, "version-incompatible"

