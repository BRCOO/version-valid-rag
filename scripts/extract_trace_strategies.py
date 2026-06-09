from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract or remove strategies from a JSONL trace.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--strategies", required=True, help="Comma-separated strategy names.")
    parser.add_argument("--matching-out", default=None)
    parser.add_argument("--remaining-out", default=None)
    args = parser.parse_args()

    strategies = {item.strip() for item in args.strategies.split(",") if item.strip()}
    matching: list[str] = []
    remaining: list[str] = []
    with Path(args.input).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("strategy") in strategies:
                matching.append(line)
            else:
                remaining.append(line)

    if args.matching_out:
        _write_lines(Path(args.matching_out), matching)
    if args.remaining_out:
        _write_lines(Path(args.remaining_out), remaining)

    print(f"matching={len(matching)}")
    print(f"remaining={len(remaining)}")


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(lines)


if __name__ == "__main__":
    main()
