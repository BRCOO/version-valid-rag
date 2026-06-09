import tempfile
import unittest
from pathlib import Path

from version_rag.environments import find_environment, load_environments


class EnvironmentsTest(unittest.TestCase):
    def test_load_and_find_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "envs.json"
            path.write_text(
                '[{"env_id":"pydantic-2.5","package":"pydantic","version":"2.5",'
                '"python_executable":"C:/venv/python.exe"}]',
                encoding="utf-8",
            )
            envs = load_environments(path)
            env = find_environment(envs, "pydantic", "2.5")
            self.assertIsNotNone(env)
            self.assertEqual(env.python_executable, "C:/venv/python.exe")
            self.assertIsNone(find_environment(envs, "pydantic", "1.10"))

    def test_load_single_environment_object_with_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "envs.json"
            path.write_text(
                '\ufeff{"env_id":"pydantic-2.5","package":"pydantic","version":"2.5",'
                '"python_executable":"C:/venv/python.exe"}',
                encoding="utf-8",
            )
            envs = load_environments(path)
            self.assertEqual(len(envs), 1)
            self.assertEqual(envs[0].env_id, "pydantic-2.5")


if __name__ == "__main__":
    unittest.main()
