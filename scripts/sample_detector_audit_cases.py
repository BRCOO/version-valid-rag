from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


FINAL = "version-filtered-rag-classified-repair-select-llm"
SELF_DEBUG = "version-filtered-rag-self-debug-repair-llm"


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample trace cases for manual stale-detector audit.")
    parser.add_argument("traces", nargs="+", help="Trace JSONL paths or glob patterns.")
    parser.add_argument("--out", default="docs/detector_manual_audit_sample.md")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--per-bucket", type=int, default=8)
    args = parser.parse_args()

    rows = _dedupe(list(_load_rows(_expand_paths(args.traces))))
    buckets = _build_buckets(rows)
    rng = random.Random(args.seed)

    sections = [
        "# Detector Manual Audit Sample",
        "This file samples trace rows for human review of stale-detector behavior. It does not assign manual labels by itself.",
        "",
        f"Seed: `{args.seed}`. Maximum cases per bucket: `{args.per_bucket}`.",
    ]
    for bucket_name, bucket_rows in buckets.items():
        sampled = _sample(bucket_rows, args.per_bucket, rng)
        sections.append(_bucket_section(bucket_name, sampled, len(bucket_rows)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} with {sum(min(len(rows), args.per_bucket) for rows in buckets.values())} sampled cases.")


def _expand_paths(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(Path().glob(pattern)) if any(ch in pattern for ch in "*?[]") else [Path(pattern)]
        paths.extend(path for path in matches if path.exists())
    return paths


def _load_rows(paths: list[Path]) -> Iterable[dict[str, Any]]:
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                response = item.get("response") or {}
                item["_model"] = str(response.get("model") or _model_from_path(path))
                yield item


def _dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        deduped[(str(row["_model"]), str(row["strategy"]), str(row["task_id"]))] = row
    return list(deduped.values())


def _build_buckets(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        strategy = str(row["strategy"])
        stale = bool(row.get("stale_api_used"))
        near = bool(row.get("near_stale_api_used"))
        passed = bool(row.get("passed"))
        pass_sf = bool(row.get("pass_and_stale_free"))
        selected = str(row.get("selected_candidate") or "")
        if strategy == FINAL and pass_sf:
            buckets["final_pass_stale_free"].append(row)
        if strategy == FINAL and not pass_sf and not (stale or near):
            buckets["final_stale_free_failure_or_rejection"].append(row)
        if strategy == SELF_DEBUG and (stale or near):
            buckets["self_debug_stale_flagged"].append(row)
        if near and not stale:
            buckets["near_only_boundary"].append(row)
        if strategy == FINAL and selected in {"repair", "stale_guard", "rejected"}:
            buckets[f"final_selected_{selected}"].append(row)
    return dict(sorted(buckets.items()))


def _sample(rows: list[dict[str, Any]], limit: int, rng: random.Random) -> list[dict[str, Any]]:
    if len(rows) <= limit:
        return rows
    return [rows[index] for index in sorted(rng.sample(range(len(rows)), limit))]


def _bucket_section(name: str, rows: list[dict[str, Any]], total: int) -> str:
    lines = [f"## {name}", "", f"Sampled {len(rows)} of {total} rows."]
    for index, row in enumerate(rows, start=1):
        lines.extend(_case_block(index, row))
    return "\n".join(lines)


def _case_block(index: int, row: dict[str, Any]) -> list[str]:
    response = _selected_response(row)
    code = str(response.get("code") or "")
    validation = row.get("validation") or {}
    forbidden = ", ".join(str(item) for item in row.get("forbidden_symbols", []))
    expected = ", ".join(str(item) for item in row.get("expected_symbols", []))
    return [
        "",
        f"### Case {index}: `{row.get('task_id')}` / `{row.get('_model')}` / `{row.get('strategy')}`",
        "",
        f"- Package: `{row.get('package')}` `{row.get('target_version')}`",
        f"- Selected candidate: `{row.get('selected_candidate') or 'final'}`",
        f"- Passed: `{bool(row.get('passed'))}`; Pass+SF: `{bool(row.get('pass_and_stale_free'))}`",
        f"- Exact stale: `{bool(row.get('stale_api_used'))}`; Near stale: `{bool(row.get('near_stale_api_used'))}`",
        f"- Expected symbols: `{expected}`",
        f"- Forbidden symbols: `{forbidden}`",
        f"- Validation returncode: `{validation.get('returncode')}`",
        "",
        "```python",
        _truncate(code, 2200),
        "```",
    ]


def _selected_response(row: dict[str, Any]) -> dict[str, Any]:
    selected = str(row.get("selected_candidate") or "final")
    if selected == "repair":
        return row.get("repair_response") or row.get("response") or {}
    if selected == "stale_guard":
        return row.get("stale_guard_response") or row.get("response") or {}
    return row.get("response") or {}


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + f"\n# ... truncated {len(text) - max_chars} chars"


def _model_from_path(path: Path) -> str:
    name = path.stem
    marker = "openrouter_"
    if marker in name:
        return name.split(marker, 1)[1].split("_stage2", 1)[0]
    return name


if __name__ == "__main__":
    main()
