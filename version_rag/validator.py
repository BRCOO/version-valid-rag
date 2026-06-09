from __future__ import annotations

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .models import ValidationCase


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    returncode: int
    stdout: str
    stderr: str
    python_executable: str


@dataclass(frozen=True)
class CaseValidationResult:
    task_id: str
    package: str
    target_version: str
    compatible: ValidationResult
    stale: ValidationResult

    @property
    def separates_versions(self) -> bool:
        return self.compatible.passed and not self.stale.passed


def validate_python_snippet(
    code: str,
    timeout_seconds: int = 10,
    python_executable: str | Path | None = None,
) -> ValidationResult:
    """Execute a small Python snippet in a temporary file.

    This is a prototype hook. It does not install package versions. Pass a
    version-specific virtual environment's Python executable to evaluate code
    against a target package version.
    """

    executable = str(python_executable or sys.executable)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "snippet.py"
        path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [executable, str(path)],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = _decode_timeout_stream(exc.stdout)
            stderr = _decode_timeout_stream(exc.stderr)
            if stderr:
                stderr = f"{stderr}\nTimed out after {timeout_seconds} seconds"
            else:
                stderr = f"Timed out after {timeout_seconds} seconds"
            return ValidationResult(
                passed=False,
                returncode=-1,
                stdout=stdout,
                stderr=stderr,
                python_executable=executable,
            )
    return ValidationResult(
        passed=proc.returncode == 0,
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        python_executable=executable,
    )


def _decode_timeout_stream(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def validate_case(
    case: ValidationCase,
    python_executable: str | Path | None = None,
    timeout_seconds: int = 10,
) -> CaseValidationResult:
    compatible = validate_python_snippet(
        case.compatible_code,
        timeout_seconds=timeout_seconds,
        python_executable=python_executable,
    )
    stale = validate_python_snippet(
        case.stale_code,
        timeout_seconds=timeout_seconds,
        python_executable=python_executable,
    )
    return CaseValidationResult(
        task_id=case.task_id,
        package=case.package,
        target_version=case.target_version,
        compatible=compatible,
        stale=stale,
    )
