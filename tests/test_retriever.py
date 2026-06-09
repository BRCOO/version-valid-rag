import unittest
from pathlib import Path

from version_rag.data import load_chunks, load_tasks
from version_rag.retriever import LexicalRetriever


ROOT = Path(__file__).resolve().parents[1]


class RetrieverTest(unittest.TestCase):
    def setUp(self):
        chunks = load_chunks(ROOT / "data" / "version_rag" / "evidence_chunks.jsonl")
        self.tasks = load_tasks(ROOT / "data" / "version_rag" / "tasks.jsonl")
        self.retriever = LexicalRetriever(chunks)

    def test_version_aware_prefers_pydantic_v2_chunk(self):
        task = next(task for task in self.tasks if task.task_id == "pydantic-v2-dump")
        result = self.retriever.search(task, top_k=1, version_aware=True)[0]
        self.assertEqual(result.chunk.chunk_id, "pydantic-v2-basemodel-model-dump")

    def test_plain_can_rank_stale_evidence(self):
        task = next(task for task in self.tasks if task.task_id == "openai-v1-chat")
        plain_ids = [result.chunk.chunk_id for result in self.retriever.search(task, top_k=2, version_aware=False)]
        self.assertIn("openai-old-chatcompletion", plain_ids)

    def test_version_aware_prefers_openai_v1_chunk(self):
        task = next(task for task in self.tasks if task.task_id == "openai-v1-chat")
        result = self.retriever.search(task, top_k=1, version_aware=True)[0]
        self.assertEqual(result.chunk.chunk_id, "openai-v1-client-chat")


if __name__ == "__main__":
    unittest.main()

