from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .environments import RuntimeEnvironment, find_environment
from .models import ValidationCase
from .validator import CaseValidationResult, validate_case


@dataclass(frozen=True)
class ExecutionRunResult:
    case: ValidationCase
    environment: RuntimeEnvironment | None
    result: CaseValidationResult | None
    skipped_reason: str | None = None


def run_validation_cases(
    cases: list[ValidationCase],
    environments: list[RuntimeEnvironment],
    use_current_python: bool = False,
    timeout_seconds: int = 10,
) -> list[ExecutionRunResult]:
    rows: list[ExecutionRunResult] = []
    for case in cases:
        environment = find_environment(environments, case.package, case.target_version)
        if use_current_python:
            python_executable: str | Path | None = None
        elif environment is None:
            rows.append(
                ExecutionRunResult(
                    case=case,
                    environment=None,
                    result=None,
                    skipped_reason="missing-environment",
                )
            )
            continue
        else:
            python_executable = environment.python_executable
        result = validate_case(
            case,
            python_executable=python_executable,
            timeout_seconds=timeout_seconds,
        )
        rows.append(
            ExecutionRunResult(
                case=case,
                environment=environment,
                result=result,
            )
        )
    return rows

