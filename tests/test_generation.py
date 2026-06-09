import unittest

from version_rag.generation import (
    DIRECT_MOCK,
    PLAIN_RAG_MOCK,
    VERSION_AWARE_RAG_MOCK,
    VERSION_AWARE_REPAIR_MOCK,
    build_mock_candidate,
    contains_forbidden_symbol,
    contains_near_stale_symbol,
    evaluate_generation_strategies,
    summarize_generation,
)
from version_rag.models import EvidenceChunk, Task, ValidationCase
from version_rag.retriever import LexicalRetriever


class GenerationTest(unittest.TestCase):
    def setUp(self):
        self.task = Task(
            task_id="toy",
            package="pkg",
            target_version="2.0",
            query="Use the current API.",
            expected_symbols=("new_api",),
            forbidden_symbols=("old_api",),
        )
        self.case = ValidationCase(
            task_id="toy",
            package="pkg",
            target_version="2.0",
            compatible_code="print('compatible')",
            stale_code="old_api()\nraise RuntimeError('stale')",
        )
        self.retriever = LexicalRetriever(
            [
                EvidenceChunk(
                    chunk_id="old",
                    package="pkg",
                    version_range="<2",
                    symbols=("old_api",),
                    text="Use the old API.",
                    source="old-doc",
                    deprecated=True,
                ),
                EvidenceChunk(
                    chunk_id="new",
                    package="pkg",
                    version_range=">=2,<3",
                    symbols=("new_api",),
                    text="Use the current API.",
                    source="new-doc",
                ),
            ]
        )

    def test_forbidden_symbol_detection_handles_dotted_and_plain_symbols(self):
        dotted_task = Task(
            task_id="openai",
            package="openai-python",
            target_version="1.40",
            query="chat",
            expected_symbols=("client.chat.completions.create",),
            forbidden_symbols=("openai.ChatCompletion.create",),
        )
        self.assertTrue(contains_forbidden_symbol("openai.ChatCompletion.create()", dotted_task))
        self.assertTrue(contains_forbidden_symbol("from openai import ChatCompletion\nChatCompletion.create()", dotted_task))
        self.assertTrue(contains_forbidden_symbol("import openai as oa\noa.ChatCompletion.create()", dotted_task))
        self.assertFalse(contains_forbidden_symbol("import openai\nclient = openai.OpenAI(api_key='sk')", dotted_task))
        self.assertTrue(contains_forbidden_symbol("old_api()", self.task))
        self.assertFalse(contains_forbidden_symbol("new_api()", self.task))

        keyword_task = Task(
            task_id="fastapi-query-pattern",
            package="fastapi",
            target_version="0.115",
            query="query pattern",
            expected_symbols=("pattern",),
            forbidden_symbols=("regex",),
        )
        self.assertTrue(contains_forbidden_symbol("Query(regex='^[a-z]+$')", keyword_task))
        self.assertFalse(contains_forbidden_symbol("Query(pattern='^[a-z]+$')", keyword_task))

        import_path_task = Task(
            task_id="lc",
            package="langchain",
            target_version="0.2",
            query="document",
            expected_symbols=("langchain_core.documents.Document",),
            forbidden_symbols=("langchain.schema.Document",),
        )
        self.assertTrue(contains_forbidden_symbol("from langchain.schema import Document\nDocument()", import_path_task))
        self.assertFalse(contains_forbidden_symbol("from langchain_core.documents import Document\nDocument()", import_path_task))

        callable_keyword_task = Task(
            task_id="httpx-proxy",
            package="httpx",
            target_version="0.28",
            query="Configure an HTTPX proxy.",
            expected_symbols=("proxy",),
            forbidden_symbols=("httpx.Client.proxies",),
        )
        self.assertTrue(
            contains_forbidden_symbol(
                "import httpx\nclient = httpx.Client(proxies='http://localhost:8080')",
                callable_keyword_task,
            )
        )
        self.assertFalse(
            contains_forbidden_symbol(
                "import httpx\nclient = httpx.Client(proxy='http://localhost:8080')",
                callable_keyword_task,
            )
        )
        self.assertFalse(
            contains_forbidden_symbol(
                "proxies = {'http://': 'http://localhost:8080'}",
                callable_keyword_task,
            )
        )

        typed_keyword_task = Task(
            task_id="httpx-verify",
            package="httpx",
            target_version="0.28",
            query="Configure SSL verification.",
            expected_symbols=("ssl.create_default_context",),
            forbidden_symbols=("httpx.Client.verify:str",),
        )
        self.assertTrue(
            contains_forbidden_symbol(
                "import httpx\nclient = httpx.Client(verify='client.pem')",
                typed_keyword_task,
            )
        )
        self.assertFalse(
            contains_forbidden_symbol(
                "import ssl, httpx\nclient = httpx.Client(verify=ssl.create_default_context())",
                typed_keyword_task,
            )
        )

        config_task = Task(
            task_id="pydantic-config",
            package="pydantic",
            target_version="2.5",
            query="config",
            expected_symbols=("ConfigDict",),
            forbidden_symbols=("json_encoders", "allow_population_by_field_name"),
        )
        self.assertTrue(contains_forbidden_symbol("class Config:\n    json_encoders = {}", config_task))
        self.assertTrue(
            contains_forbidden_symbol("class Config:\n    allow_population_by_field_name = True", config_task)
        )

    def test_near_stale_detection_tracks_adjacent_import_path_variants(self):
        text_splitter_task = Task(
            task_id="lc-text-splitter",
            package="langchain",
            target_version="0.2",
            query="text splitter",
            expected_symbols=("langchain_text_splitters.RecursiveCharacterTextSplitter",),
            forbidden_symbols=("langchain.text_splitter.RecursiveCharacterTextSplitter",),
        )
        exact = "from langchain.text_splitter import RecursiveCharacterTextSplitter"
        near = "from langchain.text_splitters import RecursiveCharacterTextSplitter"
        compatible = "from langchain_text_splitters import RecursiveCharacterTextSplitter"

        self.assertTrue(contains_forbidden_symbol(exact, text_splitter_task))
        self.assertFalse(contains_near_stale_symbol(exact, text_splitter_task))
        self.assertFalse(contains_forbidden_symbol(near, text_splitter_task))
        self.assertTrue(contains_near_stale_symbol(near, text_splitter_task))
        self.assertFalse(contains_forbidden_symbol(compatible, text_splitter_task))
        self.assertFalse(contains_near_stale_symbol(compatible, text_splitter_task))

    def test_near_stale_detection_does_not_collapse_plain_underscore_symbols(self):
        task = Task(
            task_id="sqlalchemy-declarative-base",
            package="sqlalchemy",
            target_version="2.0",
            query="Use DeclarativeBase.",
            expected_symbols=("DeclarativeBase",),
            forbidden_symbols=("declarative_base",),
        )

        compatible = "from sqlalchemy.orm import DeclarativeBase\nclass Base(DeclarativeBase):\n    pass"

        self.assertFalse(contains_forbidden_symbol(compatible, task))
        self.assertFalse(contains_near_stale_symbol(compatible, task))

    def test_near_stale_detection_avoids_safe_current_neighbors(self):
        proxy_task = Task(
            task_id="httpx-proxy",
            package="httpx",
            target_version="0.28",
            query="Use singular proxy.",
            expected_symbols=("proxy",),
            forbidden_symbols=("proxies",),
        )
        self.assertFalse(contains_near_stale_symbol("httpx.Client(proxy='http://localhost:8080')", proxy_task))

        numpy_inf_task = Task(
            task_id="numpy-inf",
            package="numpy",
            target_version="2.0",
            query="Use lowercase inf.",
            expected_symbols=("np.inf",),
            forbidden_symbols=("np.Inf",),
        )
        self.assertFalse(contains_forbidden_symbol("import numpy as np\nnp.inf", numpy_inf_task))
        self.assertTrue(contains_forbidden_symbol("import numpy as np\nnp.Inf", numpy_inf_task))

        numpy_ptp_task = Task(
            task_id="numpy-ptp",
            package="numpy",
            target_version="2.0",
            query="Use np.ptp.",
            expected_symbols=("np.ptp",),
            forbidden_symbols=("ndarray.ptp",),
        )
        self.assertFalse(contains_forbidden_symbol("import numpy as np\nnp.ptp([1, 2])", numpy_ptp_task))
        self.assertTrue(contains_forbidden_symbol("arr.ptp()", numpy_ptp_task))

    def test_near_stale_detection_does_not_pluralize_dotted_api_leaf(self):
        task = Task(
            task_id="sklearn-random-state",
            package="scikit-learn",
            target_version="1.4",
            query="Use check_random_state.",
            expected_symbols=("check_random_state",),
            forbidden_symbols=("np.random.seed",),
        )

        compatible = "import numpy as np\nassert np.random.RandomState is not None"

        self.assertFalse(contains_forbidden_symbol(compatible, task))
        self.assertFalse(contains_near_stale_symbol(compatible, task))

    def test_mock_generation_uses_stale_without_grounding(self):
        candidate = build_mock_candidate(self.task, self.case, self.retriever, DIRECT_MOCK)
        self.assertEqual(candidate.source, "stale-oracle")
        self.assertTrue(candidate.stale_api_used)

    def test_version_aware_mock_uses_compatible_candidate(self):
        candidate = build_mock_candidate(self.task, self.case, self.retriever, VERSION_AWARE_RAG_MOCK, top_k=1)
        self.assertEqual(candidate.source, "compatible-oracle")
        self.assertFalse(candidate.stale_api_used)

    def test_generation_summary_tracks_pass_and_repair(self):
        rows = evaluate_generation_strategies(
            tasks=[self.task],
            cases=[self.case],
            retriever=self.retriever,
            environments=[],
            strategies=(DIRECT_MOCK, VERSION_AWARE_RAG_MOCK, VERSION_AWARE_REPAIR_MOCK),
            top_k=1,
            use_current_python=True,
        )
        summary = {row.strategy: row for row in summarize_generation(rows)}
        self.assertEqual(summary[DIRECT_MOCK].pass_rate, 0.0)
        self.assertEqual(summary[VERSION_AWARE_RAG_MOCK].pass_rate, 1.0)
        self.assertEqual(summary[VERSION_AWARE_REPAIR_MOCK].pass_rate, 1.0)
        self.assertEqual(summary[VERSION_AWARE_REPAIR_MOCK].repair_attempt_rate, 0.0)

    def test_repair_summary_keeps_initial_retrieval_risk(self):
        rows = evaluate_generation_strategies(
            tasks=[self.task],
            cases=[self.case],
            retriever=self.retriever,
            environments=[],
            strategies=(VERSION_AWARE_REPAIR_MOCK,),
            top_k=2,
            use_current_python=True,
        )
        summary = summarize_generation(rows)[0]
        self.assertEqual(summary.pass_rate, 1.0)
        self.assertEqual(summary.stale_api_rate, 0.0)
        self.assertEqual(summary.topk_forbidden_rate, 1.0)
        self.assertEqual(summary.repair_attempt_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
