import unittest
from pathlib import Path

from version_rag.conflicts import detect_conflicts
from version_rag.data import load_chunks, load_tasks


ROOT = Path(__file__).resolve().parents[1]


class ConflictTest(unittest.TestCase):
    def test_detects_stale_and_deprecated_chunk(self):
        chunks = load_chunks(ROOT / "data" / "version_rag" / "evidence_chunks.jsonl")
        tasks = load_tasks(ROOT / "data" / "version_rag" / "tasks.jsonl")
        task = next(task for task in tasks if task.task_id == "pydantic-v2-dump")
        stale = next(chunk for chunk in chunks if chunk.chunk_id == "pydantic-v1-basemodel-dict")
        conflicts = detect_conflicts(task, [stale])
        kinds = {conflict.kind for conflict in conflicts}
        self.assertIn("version-incompatible", kinds)
        self.assertIn("deprecated", kinds)
        self.assertIn("forbidden-symbol", kinds)


if __name__ == "__main__":
    unittest.main()

