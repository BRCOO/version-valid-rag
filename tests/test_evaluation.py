import unittest
from pathlib import Path

from version_rag.data import load_chunks, load_tasks
from version_rag.evaluation import evaluate_retriever, summarize
from version_rag.retriever import LexicalRetriever


ROOT = Path(__file__).resolve().parents[1]


class EvaluationTest(unittest.TestCase):
    def test_version_aware_improves_top1_compatibility(self):
        chunks = load_chunks(ROOT / "data" / "version_rag" / "evidence_chunks.jsonl")
        tasks = load_tasks(ROOT / "data" / "version_rag" / "tasks.jsonl")
        retriever = LexicalRetriever(chunks)
        plain = summarize(evaluate_retriever(retriever, tasks, top_k=3, version_aware=False))
        aware = summarize(evaluate_retriever(retriever, tasks, top_k=3, version_aware=True))
        self.assertGreaterEqual(aware.top1_compatible_rate, plain.top1_compatible_rate)
        self.assertGreaterEqual(aware.top1_expected_symbol_rate, plain.top1_expected_symbol_rate)


if __name__ == "__main__":
    unittest.main()

