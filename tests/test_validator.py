import sys
import unittest

from version_rag.validator import validate_python_snippet


class ValidatorTest(unittest.TestCase):
    def test_validate_python_snippet_uses_current_python_by_default(self):
        result = validate_python_snippet("print('ok')")
        self.assertTrue(result.passed)
        self.assertIn("ok", result.stdout)
        self.assertEqual(result.python_executable, sys.executable)

    def test_validate_python_snippet_timeout_is_failure_result(self):
        result = validate_python_snippet(
            "import time\nwhile True:\n    time.sleep(0.1)",
            timeout_seconds=1,
        )

        self.assertFalse(result.passed)
        self.assertEqual(result.returncode, -1)
        self.assertIn("Timed out after 1 seconds", result.stderr)


if __name__ == "__main__":
    unittest.main()
