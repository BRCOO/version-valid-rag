from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from version_rag.data import load_tasks
from version_rag.generation import contains_forbidden_symbol, contains_near_stale_symbol


FINAL = "version-filtered-rag-classified-repair-select-llm"
SELF_DEBUG = "version-filtered-rag-self-debug-repair-llm"


@dataclass(frozen=True)
class Candidate:
    name: str
    code: str
    passed: bool
    exact_stale: bool
    near_stale: bool

    @property
    def stale_or_near(self) -> bool:
        return self.exact_stale or self.near_stale

    @property
    def pass_sf_exact(self) -> bool:
        return self.passed and not self.exact_stale

    @property
    def pass_sf_full(self) -> bool:
        return self.passed and not self.stale_or_near


@dataclass(frozen=True)
class TraceRecord:
    model: str
    strategy: str
    task_id: str
    selected_candidate: str
    passed: bool
    exact_stale: bool
    near_stale: bool
    pass_sf: bool
    prompt_exposes_forbidden: bool
    repair_prompt_exposes_forbidden: bool
    guard_prompt_exposes_forbidden: bool
    prompt_exposes_expected: bool
    repair_prompt_exposes_expected: bool
    guard_prompt_exposes_expected: bool
    candidates: tuple[Candidate, ...]

    @property
    def stale_or_near(self) -> bool:
        return self.exact_stale or self.near_stale


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze detector robustness and prompt-leakage defenses from existing LLM traces."
    )
    parser.add_argument("--tasks", default="data/version_rag/tasks.stage2-150.jsonl")
    parser.add_argument("--out", default="docs/detector_leakage_defense_report.md")
    parser.add_argument("--csv-out", default="paper/aaai2026/figures/source_data/detector_leakage_defense.csv")
    parser.add_argument("traces", nargs="+", help="Trace JSONL paths or glob patterns.")
    args = parser.parse_args()

    tasks = {task.task_id: task for task in load_tasks(args.tasks)}
    paths = _expand_paths(args.traces)
    records = _dedupe_records(list(_load_records(paths, tasks)))
    if not records:
        raise SystemExit("No trace rows loaded.")

    report = "\n\n".join(
        [
            "# Detector Robustness and Leakage-Defense Analysis",
            _scope_block(paths, records),
            _prompt_exposure_block(records),
            _repair_exposure_control_block(records),
            _detector_only_block(records),
            _exact_near_block(records),
            _candidate_trace_availability_block(records),
            _paper_takeaway_block(records),
        ]
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report + "\n", encoding="utf-8")
    _write_csv(Path(args.csv_out), records)
    print(report)


def _expand_paths(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(Path().glob(pattern)) if any(ch in pattern for ch in "*?[]") else [Path(pattern)]
        paths.extend(path for path in matches if path.exists())
    return paths


def _load_records(paths: list[Path], tasks: dict[str, Any]) -> Iterable[TraceRecord]:
    for path in paths:
        for item in _read_jsonl(path):
            task_id = str(item["task_id"])
            task = tasks.get(task_id)
            if task is None:
                continue
            model = _model_from_item_or_path(item, path)
            strategy = str(item["strategy"])
            candidates = _candidate_states(item, task)
            prompt = item.get("prompt") or {}
            repair_prompt = item.get("repair_prompt") or {}
            guard_prompt = item.get("stale_guard_prompt") or {}
            yield TraceRecord(
                model=model,
                strategy=strategy,
                task_id=task_id,
                selected_candidate=str(item.get("selected_candidate") or "final"),
                passed=bool(item.get("passed", False)),
                exact_stale=bool(item.get("stale_api_used", False)),
                near_stale=bool(item.get("near_stale_api_used", False)),
                pass_sf=bool(item.get("pass_and_stale_free", False)),
                prompt_exposes_forbidden=_prompt_exposes(prompt, "Do not use these stale or forbidden API symbols:"),
                repair_prompt_exposes_forbidden=_prompt_exposes(
                    repair_prompt, "Do not use these stale or forbidden API symbols:"
                ),
                guard_prompt_exposes_forbidden=_prompt_exposes(
                    guard_prompt, "Do not use these stale or forbidden API symbols:"
                ),
                prompt_exposes_expected=_prompt_exposes(prompt, "Expected API symbols:"),
                repair_prompt_exposes_expected=_prompt_exposes(repair_prompt, "Expected API symbols:"),
                guard_prompt_exposes_expected=_prompt_exposes(guard_prompt, "Expected API symbols:"),
                candidates=candidates,
            )


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _dedupe_records(records: list[TraceRecord]) -> list[TraceRecord]:
    deduped: dict[tuple[str, str, str], TraceRecord] = {}
    for record in records:
        deduped[(record.model, record.strategy, record.task_id)] = record
    return list(deduped.values())


def _candidate_states(item: dict[str, Any], task: Any) -> tuple[Candidate, ...]:
    candidates: list[Candidate] = []
    for name, response_key, validation_key in [
        ("initial", "response", "initial_validation"),
        ("repair", "repair_response", None),
        ("stale_guard", "stale_guard_response", "stale_guard_validation"),
    ]:
        response = item.get(response_key) or {}
        code = str(response.get("code") or "")
        if not code:
            continue
        validation = item.get(validation_key) if validation_key else None
        if validation is None:
            if name == "initial" and item.get("initial_validation") is None:
                validation = item.get("validation")
            elif name == "repair":
                validation = item.get("validation") if item.get("selected_candidate") == "repair" else None
        passed = bool((validation or {}).get("passed", False))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            exact_stale = contains_forbidden_symbol(code, task)
            near_stale = contains_near_stale_symbol(code, task)
        candidates.append(Candidate(name=name, code=code, passed=passed, exact_stale=exact_stale, near_stale=near_stale))
    return tuple(candidates)


def _prompt_exposes(prompt: dict[str, Any], marker: str) -> bool:
    return marker in str(prompt.get("user") or "")


def _model_from_item_or_path(item: dict[str, Any], path: Path) -> str:
    response = item.get("response") or {}
    model = response.get("model")
    if model:
        return str(model)
    name = path.stem
    marker = "openrouter_"
    if marker in name:
        return name.split(marker, 1)[1].split("_stage2", 1)[0]
    return name


def _scope_block(paths: list[Path], records: list[TraceRecord]) -> str:
    strategies = sorted({record.strategy for record in records})
    models = sorted({record.model for record in records})
    return "\n".join(
        [
            "## Scope",
            "",
            f"- Trace files: {len(paths)}",
            f"- Deduplicated rows: {len(records)}",
            f"- Models: {len(models)}",
            f"- Strategies: {len(strategies)}",
            f"- Model-task keys per full strategy: {Counter(record.strategy for record in records).most_common(1)[0][1]}",
        ]
    )


def _prompt_exposure_block(records: list[TraceRecord]) -> str:
    lines = [
        "## Prompt Exposure Audit",
        "",
        "| Strategy | Rows | Initial expected | Initial forbidden | Repair expected | Repair forbidden | Guard forbidden |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy, group in _group_by_strategy(records).items():
        lines.append(
            f"| `{strategy}` | {len(group)} | "
            f"{_sum(group, 'prompt_exposes_expected')}/{len(group)} | "
            f"{_sum(group, 'prompt_exposes_forbidden')}/{len(group)} | "
            f"{_sum(group, 'repair_prompt_exposes_expected')}/{len(group)} | "
            f"{_sum(group, 'repair_prompt_exposes_forbidden')}/{len(group)} | "
            f"{_sum(group, 'guard_prompt_exposes_forbidden')}/{len(group)} |"
        )
    lines.extend(
        [
            "",
            "Interpretation: this table separates ordinary task-symbol exposure from stale-symbol exposure. "
            "The strongest leakage concern is any strategy whose repair or guard prompt directly lists forbidden symbols.",
        ]
    )
    return "\n".join(lines)


def _detector_only_block(records: list[TraceRecord]) -> str:
    rows = [record for record in records if record.strategy in {SELF_DEBUG, FINAL}]
    groups = _group_by_strategy(rows)
    lines = [
        "## Detector-Only Post-Filter Counterfactual",
        "",
        "| Policy | Rows | Pass+SF | Exact stale | Near stale | Stale-or-near | Rejected stale outputs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy in [SELF_DEBUG, FINAL]:
        group = groups.get(strategy, [])
        if not group:
            continue
        lines.append(
            f"| `{_short(strategy)}` observed | {len(group)} | "
            f"{_sum(group, 'pass_sf')}/{len(group)} | "
            f"{_sum(group, 'exact_stale')}/{len(group)} | "
            f"{_sum(group, 'near_stale')}/{len(group)} | "
            f"{sum(record.stale_or_near for record in group)}/{len(group)} | -- |"
        )
    self_debug = groups.get(SELF_DEBUG, [])
    if self_debug:
        kept = [record for record in self_debug if not record.stale_or_near]
        lines.append(
            f"| `self-debug + detector-only reject` | {len(self_debug)} | "
            f"{sum(record.passed and not record.stale_or_near for record in kept)}/{len(self_debug)} | "
            f"0/{len(self_debug)} | 0/{len(self_debug)} | 0/{len(self_debug)} | "
            f"{sum(record.stale_or_near for record in self_debug)}/{len(self_debug)} |"
        )
    lines.extend(
        [
            "",
            "Interpretation: detector-only rejection can remove selected stale outputs, but it cannot recover an alternate stale-free candidate. "
            "The comparison to Final distinguishes post-hoc rejection from candidate selection.",
        ]
    )
    return "\n".join(lines)


def _repair_exposure_control_block(records: list[TraceRecord]) -> str:
    rows = [record for record in records if record.strategy in {SELF_DEBUG, FINAL}]
    groups = _group_by_strategy(rows)
    lines = [
        "## Matched Repair-Exposure Control",
        "",
        "| Strategy | Rows | Repair prompts with forbidden list | Guard prompts with forbidden list | Pass+SF | Stale-or-near |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for strategy in [SELF_DEBUG, FINAL]:
        group = groups.get(strategy, [])
        if not group:
            continue
        lines.append(
            f"| `{_short(strategy)}` | {len(group)} | "
            f"{_sum(group, 'repair_prompt_exposes_forbidden')}/{len(group)} | "
            f"{_sum(group, 'guard_prompt_exposes_forbidden')}/{len(group)} | "
            f"{_sum(group, 'pass_sf')}/{len(group)} | "
            f"{sum(record.stale_or_near for record in group)}/{len(group)} |"
        )
    lines.extend(
        [
            "",
            "Interpretation: self-debug and Final both expose forbidden symbols in repair prompts when repair is attempted. "
            "Therefore, Final's zero-stale result should be attributed to the stale-safe selection policy and guard step, not merely to seeing a forbidden-symbol list during repair.",
        ]
    )
    return "\n".join(lines)


def _exact_near_block(records: list[TraceRecord]) -> str:
    lines = [
        "## Exact-vs-Near Stale Sensitivity",
        "",
        "| Strategy | Rows | Pass+SF exact-only | Pass+SF exact+near | Exact stale | Near-only stale |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for strategy, group in _group_by_strategy(records).items():
        exact_sf = sum(record.passed and not record.exact_stale for record in group)
        full_sf = sum(record.passed and not record.stale_or_near for record in group)
        near_only = sum((not record.exact_stale) and record.near_stale for record in group)
        lines.append(
            f"| `{strategy}` | {len(group)} | {exact_sf}/{len(group)} | {full_sf}/{len(group)} | "
            f"{_sum(group, 'exact_stale')}/{len(group)} | {near_only}/{len(group)} |"
        )
    lines.extend(
        [
            "",
            "Interpretation: if exact-only and exact+near results are nearly identical, the main conclusion is not driven by aggressive near-stale matching.",
        ]
    )
    return "\n".join(lines)


def _candidate_trace_availability_block(records: list[TraceRecord]) -> str:
    final_rows = [record for record in records if record.strategy == FINAL]
    selected = Counter(record.selected_candidate for record in final_rows)
    rows_with_repair = sum(any(candidate.name == "repair" for candidate in record.candidates) for record in final_rows)
    rows_with_guard = sum(any(candidate.name == "stale_guard" for candidate in record.candidates) for record in final_rows)
    stale_free_failures = sum((not record.pass_sf) and not record.stale_or_near for record in final_rows)
    selected_lines = ["| Selected candidate | Rows |", "|---|---:|"]
    for candidate, count in sorted(selected.items()):
        selected_lines.append(f"| `{candidate}` | {count} |")
    return "\n".join(
        [
            "## Trace Candidate Availability Audit",
            "",
            f"- Final rows: {len(final_rows)}",
            f"- Rows with a saved repair candidate: {rows_with_repair}/{len(final_rows)}",
            f"- Rows with a saved stale-guard candidate: {rows_with_guard}/{len(final_rows)}",
            f"- Final stale-free failures or rejections: {stale_free_failures}/{len(final_rows)}",
            "",
            *selected_lines,
            "",
            "Interpretation: the trace stores enough candidate metadata to show when repair and guard candidates were generated, but it does not store a separate validation object for every unselected repair candidate. "
            "Use this block as a trace-availability audit, not as a full oracle over all possible candidate selections.",
        ]
    )


def _paper_takeaway_block(records: list[TraceRecord]) -> str:
    final_rows = [record for record in records if record.strategy == FINAL]
    self_rows = [record for record in records if record.strategy == SELF_DEBUG]
    final_stale = sum(record.stale_or_near for record in final_rows)
    self_stale = sum(record.stale_or_near for record in self_rows)
    return "\n".join(
        [
            "## Paper-Facing Takeaways",
            "",
            f"1. Final select remains at {final_stale}/{len(final_rows)} stale-or-near outputs under the saved detector fields.",
            f"2. Self-debug produces {self_stale}/{len(self_rows)} stale-or-near outputs; detector-only rejection is a useful baseline but should be reported as an abstaining policy.",
            "3. Prompt exposure should be disclosed: initial final-method prompts do not list forbidden symbols, while repair-stage prompts can expose forbidden symbols through stale feedback.",
            "4. The paper should avoid claiming detector-independent safety; the correct claim is detector-relative stale-safe selection.",
        ]
    )


def _write_csv(path: Path, records: list[TraceRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for strategy, group in _group_by_strategy(records).items():
        rows.append(
            {
                "kind": "prompt_exposure",
                "strategy": strategy,
                "rows": len(group),
                "initial_expected": _sum(group, "prompt_exposes_expected"),
                "initial_forbidden": _sum(group, "prompt_exposes_forbidden"),
                "repair_expected": _sum(group, "repair_prompt_exposes_expected"),
                "repair_forbidden": _sum(group, "repair_prompt_exposes_forbidden"),
                "guard_forbidden": _sum(group, "guard_prompt_exposes_forbidden"),
            }
        )
        rows.append(
            {
                "kind": "exact_near_sensitivity",
                "strategy": strategy,
                "rows": len(group),
                "pass_sf_exact_only": sum(record.passed and not record.exact_stale for record in group),
                "pass_sf_exact_near": sum(record.passed and not record.stale_or_near for record in group),
                "exact_stale": _sum(group, "exact_stale"),
                "near_only_stale": sum((not record.exact_stale) and record.near_stale for record in group),
            }
        )
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _group_by_strategy(records: Iterable[TraceRecord]) -> dict[str, list[TraceRecord]]:
    groups: dict[str, list[TraceRecord]] = defaultdict(list)
    for record in records:
        groups[record.strategy].append(record)
    return dict(sorted(groups.items()))


def _sum(records: Iterable[TraceRecord], attr: str) -> int:
    return sum(bool(getattr(record, attr)) for record in records)


def _short(strategy: str) -> str:
    return strategy.replace("version-filtered-rag-", "").replace("-llm", "")


if __name__ == "__main__":
    main()
