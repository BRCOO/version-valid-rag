import sys
import unittest

from version_rag.execution import run_validation_cases
from version_rag.models import ValidationCase


class ExecutionTest(unittest.TestCase):
    def test_run_validation_cases_with_current_python(self):
        case = ValidationCase(
            task_id="toy",
            package="stdlib",
            target_version="3",
            compatible_code="print('ok')",
            stale_code="raise RuntimeError('stale')",
        )
        rows = run_validation_cases([case], [], use_current_python=True)
        self.assertEqual(len(rows), 1)
        self.assertIsNotNone(rows[0].result)
        self.assertTrue(rows[0].result.compatible.passed)
        self.assertFalse(rows[0].result.stale.passed)
        self.assertTrue(rows[0].result.separates_versions)
        self.assertEqual(rows[0].result.compatible.python_executable, sys.executable)

    def test_run_validation_cases_skips_missing_environment(self):
        case = ValidationCase(
            task_id="toy",
            package="stdlib",
            target_version="3",
            compatible_code="print('ok')",
            stale_code="raise RuntimeError('stale')",
        )
        rows = run_validation_cases([case], [], use_current_python=False)
        self.assertEqual(rows[0].skipped_reason, "missing-environment")
        self.assertIsNone(rows[0].result)


if __name__ == "__main__":
    unittest.main()
