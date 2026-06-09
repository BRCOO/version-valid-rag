from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract the leading JSON object from a worker transcript final.")
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--raw-out", required=True)
    parser.add_argument("--json-out", required=True)
    args = parser.parse_args()

    raw = _latest_assistant_final(Path(args.transcript))
    Path(args.raw_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.raw_out).write_text(raw, encoding="utf-8")
    json_text, prefix_chars, suffix_chars = _extract_json_text(raw)
    parsed, end = json.JSONDecoder().raw_decode(json_text)
    if not isinstance(parsed, dict):
        raise ValueError("Expected the leading JSON value to be an object.")
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"raw_chars={len(raw)}")
    print(f"json_chars={end}")
    print(f"prefix_chars={prefix_chars}")
    print(f"suffix_chars={suffix_chars + len(json_text) - end}")
    print(f"keys={len(parsed)}")


def _latest_assistant_final(transcript: Path) -> str:
    finals = []
    for line in transcript.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("role") == "assistant_final":
            finals.append(row["content"])
    if not finals:
        raise ValueError(f"No assistant_final found in {transcript}")
    return finals[-1]


def _extract_json_text(raw: str) -> tuple[str, int, int]:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return fenced.group(1).strip(), fenced.start(), len(raw) - fenced.end()
    start = raw.find("{")
    if start == -1:
        raise ValueError("No JSON object start found.")
    return raw[start:], start, 0


if __name__ == "__main__":
    main()
