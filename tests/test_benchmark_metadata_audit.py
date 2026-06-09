import json
import tempfile
import unittest
from pathlib import Path

from scripts.annotate_external_provenance import annotate_external_provenance
from scripts.annotate_internal_provenance import annotate_task
from scripts.audit_benchmark_metadata import audit_benchmark_metadata


class BenchmarkMetadataAuditTest(unittest.TestCase):
    def test_internal_provenance_annotation_adds_stage2_fields(self):
        row = annotate_task(
            {
                "task_id": "toy",
                "package": "pkg",
                "target_version": "2",
                "query": "Use new API.",
                "expected_symbols": ["new_api"],
                "forbidden_symbols": ["old_api"],
                "metadata": {
                    "migration_type": "deprecated_shim",
                    "migration_tags": ["deprecated_shim"],
                },
            }
        )
        metadata = row["metadata"]
        self.assertEqual(metadata["source_type"], "internal_curated")
        self.assertEqual(metadata["source_version"], "2")
        self.assertEqual(metadata["construction_type"], "negative_stale_contrast")
        self.assertEqual(metadata["oracle_policy"], "explicit_oracle_reject")

    def test_external_provenance_overrides_selected_curated_tasks(self):
        row = annotate_external_provenance(
            annotate_task(
                {
                    "task_id": "pydantic-v2-dump",
                    "package": "pydantic",
                    "target_version": "2.5",
                    "query": "Use model_dump.",
                    "expected_symbols": ["model_dump"],
                    "forbidden_symbols": ["dict"],
                    "metadata": {
                        "migration_type": "deprecated_shim",
                        "migration_tags": ["deprecated_shim", "method_rename"],
                    },
                }
            )
        )

        metadata = row["metadata"]
        self.assertEqual(metadata["source_type"], "official_migration_guide")
        self.assertEqual(metadata["source_version"], "2.5")
        self.assertIn("Pydantic 2.5 migration guide", metadata["source_reference"])
        self.assertIn("Externally annotated", metadata["provenance_notes"])

    def test_relaxed_audit_warns_on_missing_source_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = root / "tasks.jsonl"
            cases = root / "cases.jsonl"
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
                            "migration_tags": ["removed_api"],
                        },
                    }
                ],
            )
            _write_jsonl(
                cases,
                [
                    {
                        "task_id": "toy",
                        "package": "pkg",
                        "target_version": "2",
                        "compatible_code": "print('ok')",
                        "stale_code": "old_api()",
                    }
                ],
            )

            result = audit_benchmark_metadata(tasks_path=tasks, cases_path=cases)

        self.assertTrue(result.ok)
        self.assertEqual(result.source_counts["missing"], 1)
        self.assertEqual(len(result.warnings), 1)

    def test_strict_audit_requires_external_provenance_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = root / "tasks.jsonl"
            cases = root / "cases.jsonl"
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
                            "migration_tags": ["removed_api"],
                            "source_type": "official_migration_guide",
                            "source_reference": "pkg v2 migration",
                            "source_url": "https://example.com/pkg-v2",
                            "source_version": "2.0",
                            "construction_type": "direct_migration",
                            "oracle_policy": "runtime_failure",
                            "provenance_notes": "Derived from the migration guide.",
                        },
                    }
                ],
            )
            _write_jsonl(
                cases,
                [
                    {
                        "task_id": "toy",
                        "package": "pkg",
                        "target_version": "2",
                        "compatible_code": "print('ok')",
                        "stale_code": "old_api()",
                    }
                ],
            )

            result = audit_benchmark_metadata(
                tasks_path=tasks,
                cases_path=cases,
                strict_source_metadata=True,
                min_external_rate=0.5,
                max_package_share=1.0,
            )

        self.assertTrue(result.ok)
        self.assertEqual(result.external_count, 1)


def _write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row))
            handle.write("\n")


if __name__ == "__main__":
    unittest.main()
