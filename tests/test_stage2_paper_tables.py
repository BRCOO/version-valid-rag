import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class Stage2PaperTablesTest(unittest.TestCase):
    def test_script_joins_metadata_and_trace_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = root / "tasks.jsonl"
            trace = root / "trace.jsonl"
            out = root / "out.md"

            _write_jsonl(
                tasks,
                [
                    {
                        "task_id": "toy",
                        "package": "pkg",
                        "target_version": "2",
                        "query": "Use new API.",
                        "expected_symbols": ["new_api"],
                        "forbidden_symbols": ["old_api"],
                        "metadata": {
                            "migration_type": "removed_api",
                            "source_type": "official_docs",
                            "construction_type": "negative_stale_contrast",
                        },
                    }
                ],
            )
            _write_jsonl(
                trace,
                [
                    {
                        "strategy": "version-filtered-rag-classified-repair-select-llm",
                        "task_id": "toy",
                        "package": "pkg",
                        "response": {"model": "mock-model"},
                        "passed": True,
                        "stale_or_near_api_used": False,
                        "pass_and_stale_free": True,
                        "repair_attempted": False,
                        "selected_candidate": "initial",
                    },
                    {
                        "strategy": "version-filtered-rag-self-debug-repair-llm",
                        "task_id": "toy",
                        "package": "pkg",
                        "response": {"model": "mock-model"},
                        "passed": True,
                        "stale_or_near_api_used": True,
                        "pass_and_stale_free": False,
                        "repair_attempted": True,
                        "selected_candidate": "repair",
                    },
                ],
            )

            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/analyze_stage2_paper_tables.py",
                    "--tasks",
                    str(tasks),
                    str(trace),
                    "--out",
                    str(out),
                ],
                check=False,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            text = out.read_text(encoding="utf-8")
            self.assertIn("External provenance: 1/1 (100.0%)", text)
            self.assertIn("| `removed_api` | `final` | 1 | 1/1 (100.0%) | 0/1 |", text)
            self.assertIn("| `official_docs` | 1 | 1/1 (100.0%) | 0/1 |", text)
            self.assertIn("| `initial` | 1 | 1/1 | 0/1 |", text)


def _write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row))
            handle.write("\n")


if __name__ == "__main__":
    unittest.main()
