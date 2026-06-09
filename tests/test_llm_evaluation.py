import json
import tempfile
import unittest
from pathlib import Path

from version_rag.backends import BackendResponse, DeterministicBackend, _choice_text, extract_python_code
from version_rag.llm_evaluation import evaluate_llm_generation, summarize_llm_generation
from version_rag.models import EvidenceChunk, Task, ValidationCase
from version_rag.prompts import (
    ABLATION_LLM_STRATEGIES,
    DIRECT_LLM,
    LATEST_DOC_ONLY_RAG_LLM,
    PLAIN_COPY_PRESSURE_LLM,
    PLAIN_RAG_NO_WARNING_LLM,
    PLAIN_STALE_INJECTED_LLM,
    VERSION_AWARE_RERANK_PROMPT_LLM,
    VERSION_AWARE_RAG_LLM,
    VERSION_AWARE_REPAIR_LLM,
    DOCPROMPTING_STYLE_RAG_LLM,
    ORACLE_CURRENT_DOC_RAG_LLM,
    VERSION_AWARE_STALE_INJECTED_LLM,
    VERSION_FILTERED_CLASSIFIED_REPAIR_LLM,
    VERSION_FILTERED_CLASSIFIED_SELECT_REPAIR_LLM,
    VERSION_FILTERED_CLASSIFIED_STALE_GUARD_REPAIR_LLM,
    VERSION_FILTERED_REPAIR_LLM,
    VERSION_FILTERED_RAG_LLM,
    VERSION_FILTERED_SELF_DEBUG_REPAIR_LLM,
    VERSION_PROMPT_ONLY_LLM,
    build_repair_prompt,
    build_generation_prompt,
    build_stale_injected_prompt,
)
from version_rag.retriever import LexicalRetriever
from scripts.run_stale_injection_eval import select_injection_pairs
from scripts.run_llm_generation_eval import _limit_per_package, _load_completed_pairs


class LLMEvaluationTest(unittest.TestCase):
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

    def test_prompt_includes_target_version_and_evidence(self):
        prompt = build_generation_prompt(self.task, VERSION_AWARE_RAG_LLM, self.retriever, top_k=1)
        self.assertIn("Target version: 2.0", prompt.user)
        self.assertIn("chunk_id=new", prompt.user)
        self.assertIn("Do not use", prompt.user)

    def test_ablation_prompts_separate_retrieval_and_warning_effects(self):
        plain = build_generation_prompt(self.task, PLAIN_RAG_NO_WARNING_LLM, self.retriever, top_k=2)
        prompt_only = build_generation_prompt(self.task, VERSION_PROMPT_ONLY_LLM, self.retriever, top_k=2)
        filtered = build_generation_prompt(self.task, VERSION_FILTERED_RAG_LLM, self.retriever, top_k=2)
        latest = build_generation_prompt(self.task, LATEST_DOC_ONLY_RAG_LLM, self.retriever, top_k=2)
        docprompting = build_generation_prompt(self.task, DOCPROMPTING_STYLE_RAG_LLM, self.retriever, top_k=2)
        oracle = build_generation_prompt(self.task, ORACLE_CURRENT_DOC_RAG_LLM, self.retriever, top_k=2)
        rerank = build_generation_prompt(self.task, VERSION_AWARE_RERANK_PROMPT_LLM, self.retriever, top_k=2)

        self.assertIn("old", plain.retrieved_chunk_ids)
        self.assertNotIn("Detected evidence conflicts", plain.user)
        self.assertNotIn("Do not use", plain.user)
        self.assertIn("old", prompt_only.retrieved_chunk_ids)
        self.assertIn("Detected evidence conflicts", prompt_only.user)
        self.assertEqual(filtered.retrieved_chunk_ids, ("new",))
        self.assertNotIn("old", filtered.retrieved_chunk_ids)
        self.assertEqual(latest.retrieved_chunk_ids, ("new",))
        self.assertNotIn("old", latest.retrieved_chunk_ids)
        self.assertNotIn("Do not use", latest.user)
        self.assertIn("old", docprompting.retrieved_chunk_ids)
        self.assertNotIn("Expected API symbols", docprompting.user)
        self.assertNotIn("Do not use", docprompting.user)
        self.assertEqual(oracle.retrieved_chunk_ids, ("new",))
        self.assertNotIn("old", oracle.retrieved_chunk_ids)
        self.assertNotIn("Do not use", oracle.user)
        self.assertEqual(rerank.retrieved_chunk_ids[0], "new")
        self.assertIn("Detected evidence conflicts", rerank.user)

    def test_stale_injected_prompts_control_conflict_warning(self):
        pair = select_injection_pairs(self.retriever.chunks and [self.task], self.retriever.chunks, self.retriever, 1)[0]
        plain = build_stale_injected_prompt(
            self.task,
            PLAIN_STALE_INJECTED_LLM,
            pair.current,
            pair.stale,
        )
        aware = build_stale_injected_prompt(
            self.task,
            VERSION_AWARE_STALE_INJECTED_LLM,
            pair.current,
            pair.stale,
        )
        self.assertIn("chunk_id=new", plain.user)
        self.assertIn("chunk_id=old", plain.user)
        self.assertFalse(plain.topk_forbidden_symbol_hit)
        self.assertTrue(aware.topk_forbidden_symbol_hit)
        self.assertIn("Detected evidence conflicts", aware.user)

    def test_plain_hard_distractor_hides_expected_symbols_and_orders_stale_first(self):
        pair = select_injection_pairs([self.task], self.retriever.chunks, self.retriever, 1)[0]
        prompt = build_stale_injected_prompt(
            self.task,
            PLAIN_STALE_INJECTED_LLM,
            pair.current,
            pair.stale,
            hide_expected_symbols=True,
            plain_hard_distractor=True,
        )
        self.assertEqual(prompt.retrieved_chunk_ids, ("old", "new"))
        self.assertNotIn("Expected API symbols", prompt.user)
        self.assertNotIn("Do not use", prompt.user)

    def test_copy_pressure_uses_stale_first_and_hides_expected_symbols(self):
        pair = select_injection_pairs([self.task], self.retriever.chunks, self.retriever, 1)[0]
        prompt = build_stale_injected_prompt(
            self.task,
            PLAIN_COPY_PRESSURE_LLM,
            pair.current,
            pair.stale,
        )
        self.assertEqual(prompt.retrieved_chunk_ids, ("old", "new"))
        self.assertNotIn("Expected API symbols", prompt.user)
        self.assertIn("Use the first retrieved example as the starting point", prompt.user)

    def test_stale_code_examples_expand_stale_evidence(self):
        pair = select_injection_pairs(
            [self.task],
            self.retriever.chunks,
            self.retriever,
            1,
            cases={self.task.task_id: self.case},
        )[0]
        self.assertTrue(pair.stale.chunk.chunk_id.endswith("::code-example"))
        self.assertIn("old_api()", pair.stale.chunk.text)
        self.assertNotIn("oracle rejects", pair.stale.chunk.text)

    def test_stale_injection_prefers_current_chunk_with_expected_symbol(self):
        task = Task(
            task_id="adapter",
            package="pkg",
            target_version="2.0",
            query="Validate a list without defining a full BaseModel.",
            expected_symbols=("TypeAdapter", "validate_python"),
            forbidden_symbols=("parse_obj_as",),
        )
        chunks = [
            EvidenceChunk(
                chunk_id="stale",
                package="pkg",
                version_range="<2",
                symbols=("parse_obj_as",),
                text="Old parse_obj_as validates arbitrary values.",
                source="old-doc",
                deprecated=True,
            ),
            EvidenceChunk(
                chunk_id="generic-current",
                package="pkg",
                version_range=">=2,<3",
                symbols=("model_dump",),
                text="Validate a list without defining a full BaseModel. BaseModel examples can dump models.",
                source="new-generic-doc",
            ),
            EvidenceChunk(
                chunk_id="expected-current",
                package="pkg",
                version_range=">=2,<3",
                symbols=("TypeAdapter", "validate_python"),
                text="Use TypeAdapter(list[int]).validate_python(value).",
                source="new-doc",
            ),
        ]
        pair = select_injection_pairs([task], chunks, LexicalRetriever(chunks), 1)[0]
        self.assertEqual(pair.current.chunk.chunk_id, "expected-current")

    def test_stale_injection_prefers_specific_stale_chunk(self):
        task = Task(
            task_id="cookie",
            package="fastapi",
            target_version="0.115",
            query="Write a FastAPI cookie parameter with a regular expression constraint.",
            expected_symbols=("Cookie", "pattern"),
            forbidden_symbols=("regex",),
        )
        chunks = [
            EvidenceChunk(
                chunk_id="old-query-regex",
                package="fastapi",
                version_range="<0.100",
                symbols=("Query", "regex"),
                text="Old query parameters used Query(regex=...).",
                source="old-doc",
                deprecated=True,
            ),
            EvidenceChunk(
                chunk_id="old-cookie-regex",
                package="fastapi",
                version_range="<0.100",
                symbols=("Cookie", "regex"),
                text="Old cookie parameters used Cookie(regex=...).",
                source="old-doc",
                deprecated=True,
            ),
            EvidenceChunk(
                chunk_id="new-cookie-pattern",
                package="fastapi",
                version_range=">=0.100,<1",
                symbols=("Cookie", "pattern"),
                text="Use Cookie(pattern=...).",
                source="new-doc",
            ),
        ]
        pair = select_injection_pairs([task], chunks, LexicalRetriever(chunks), 1)[0]
        self.assertEqual(pair.stale.chunk.chunk_id, "old-cookie-regex")

    def test_extract_python_code_from_markdown_fence(self):
        self.assertEqual(extract_python_code("```python\nprint('ok')\n```"), "print('ok')")
        self.assertEqual(extract_python_code("```python\nprint('ok')"), "print('ok')")
        self.assertEqual(extract_python_code("print('ok')"), "print('ok')")

    def test_choice_text_handles_null_content(self):
        choice = {"message": {"content": None, "reasoning": "print('ok')"}}
        self.assertEqual(_choice_text(choice), "print('ok')")

    def test_deterministic_llm_eval_writes_trace_and_summarizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.jsonl"
            rows = evaluate_llm_generation(
                tasks=[self.task],
                cases=[self.case],
                retriever=self.retriever,
                environments=[],
                backend=DeterministicBackend(),
                strategies=(DIRECT_LLM, VERSION_AWARE_RAG_LLM, VERSION_AWARE_REPAIR_LLM),
                top_k=1,
                use_current_python=True,
                trace_path=trace,
            )
            self.assertEqual(len(rows), 3)
            traces = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(traces), 3)
            self.assertIn("prompt", traces[0])
            self.assertNotIn("api_key", json.dumps(traces[0]).lower())

        summary = {row.strategy: row for row in summarize_llm_generation(rows)}
        self.assertEqual(summary[DIRECT_LLM].pass_rate, 0.0)
        self.assertEqual(summary[DIRECT_LLM].pass_and_stale_free_rate, 0.0)
        self.assertEqual(summary[VERSION_AWARE_RAG_LLM].pass_rate, 1.0)
        self.assertEqual(summary[VERSION_AWARE_RAG_LLM].pass_and_stale_free_rate, 1.0)
        self.assertEqual(summary[VERSION_AWARE_REPAIR_LLM].pass_rate, 1.0)
        self.assertGreater(summary[VERSION_AWARE_RAG_LLM].avg_total_tokens, 0.0)

    def test_deterministic_ablation_eval_separates_method_effects(self):
        rows = evaluate_llm_generation(
            tasks=[self.task],
            cases=[self.case],
            retriever=self.retriever,
            environments=[],
            backend=DeterministicBackend(),
            strategies=ABLATION_LLM_STRATEGIES,
            top_k=2,
            use_current_python=True,
        )
        summary = {row.strategy: row for row in summarize_llm_generation(rows)}
        self.assertEqual(summary[PLAIN_RAG_NO_WARNING_LLM].stale_or_near_api_rate, 1.0)
        self.assertEqual(summary[VERSION_PROMPT_ONLY_LLM].stale_or_near_api_rate, 0.0)
        self.assertEqual(summary[VERSION_FILTERED_RAG_LLM].stale_or_near_api_rate, 0.0)
        self.assertEqual(summary[VERSION_AWARE_RERANK_PROMPT_LLM].stale_or_near_api_rate, 0.0)

    def test_deterministic_docprompting_and_oracle_current_baselines(self):
        rows = evaluate_llm_generation(
            tasks=[self.task],
            cases=[self.case],
            retriever=self.retriever,
            environments=[],
            backend=DeterministicBackend(),
            strategies=(DOCPROMPTING_STYLE_RAG_LLM, ORACLE_CURRENT_DOC_RAG_LLM),
            top_k=2,
            use_current_python=True,
        )
        summary = {row.strategy: row for row in summarize_llm_generation(rows)}
        self.assertEqual(summary[DOCPROMPTING_STYLE_RAG_LLM].stale_or_near_api_rate, 1.0)
        self.assertEqual(summary[ORACLE_CURRENT_DOC_RAG_LLM].pass_and_stale_free_rate, 1.0)

    def test_filtered_repair_uses_filtered_initial_retrieval_and_repairs_stale_free(self):
        class FailingThenRepairBackend:
            name = "failing-then-repair"

            def generate(self, prompt, task, case=None):
                del task, case
                if prompt.strategy == VERSION_FILTERED_REPAIR_LLM:
                    code = "print('compatible')"
                else:
                    code = "raise RuntimeError('initial failure')"
                return BackendResponse(
                    code=code,
                    raw_text=code,
                    model="test-model",
                    backend=self.name,
                )

        failing_case = ValidationCase(
            task_id="toy",
            package="pkg",
            target_version="2.0",
            compatible_code="print('compatible')",
            stale_code="raise RuntimeError('initial failure')",
        )
        rows = evaluate_llm_generation(
            tasks=[self.task],
            cases=[failing_case],
            retriever=self.retriever,
            environments=[],
            backend=FailingThenRepairBackend(),
            strategies=(VERSION_FILTERED_REPAIR_LLM,),
            top_k=2,
            use_current_python=True,
        )
        row = rows[0]
        self.assertEqual(row.strategy, VERSION_FILTERED_REPAIR_LLM)
        self.assertEqual(row.prompt.retrieved_chunk_ids, ("new",))
        self.assertTrue(row.repair_attempted)
        self.assertTrue(row.repair_success)
        self.assertTrue(row.passed)
        self.assertFalse(row.stale_api_used)
        self.assertFalse(row.near_stale_api_used)
        self.assertEqual(row.repair_prompt.retrieved_chunk_ids, ("new",))

    def test_classified_filtered_repair_adds_failure_type_guidance(self):
        class FailingThenClassifiedRepairBackend:
            name = "failing-then-classified-repair"

            def generate(self, prompt, task, case=None):
                del task, case
                if prompt.strategy == VERSION_FILTERED_CLASSIFIED_REPAIR_LLM:
                    self.repair_prompt = prompt
                    code = "print('compatible')"
                else:
                    code = "import missing_module\nraise RuntimeError('initial failure')"
                return BackendResponse(
                    code=code,
                    raw_text=code,
                    model="test-model",
                    backend=self.name,
                )

        backend = FailingThenClassifiedRepairBackend()
        failing_case = ValidationCase(
            task_id="toy",
            package="pkg",
            target_version="2.0",
            compatible_code="print('compatible')",
            stale_code="raise RuntimeError('initial failure')",
        )
        rows = evaluate_llm_generation(
            tasks=[self.task],
            cases=[failing_case],
            retriever=self.retriever,
            environments=[],
            backend=backend,
            strategies=(VERSION_FILTERED_CLASSIFIED_REPAIR_LLM,),
            top_k=2,
            use_current_python=True,
        )
        row = rows[0]
        self.assertEqual(row.strategy, VERSION_FILTERED_CLASSIFIED_REPAIR_LLM)
        self.assertEqual(row.prompt.retrieved_chunk_ids, ("new",))
        self.assertTrue(row.repair_attempted)
        self.assertTrue(row.repair_success)
        self.assertIn("Failure-type repair plan:", row.repair_prompt.user)
        self.assertIn("missing-module", row.repair_prompt.user)
        self.assertIn("Do not switch to an unrelated API", row.repair_prompt.user)
        self.assertEqual(row.repair_prompt.retrieved_chunk_ids, ("new",))

    def test_self_debug_repair_is_unclassified_execution_feedback_baseline(self):
        class FailingThenSelfDebugBackend:
            name = "failing-then-self-debug"

            def generate(self, prompt, task, case=None):
                del task, case
                if prompt.strategy == VERSION_FILTERED_SELF_DEBUG_REPAIR_LLM:
                    self.repair_prompt = prompt
                    code = "print('compatible')"
                else:
                    code = "raise RuntimeError('initial failure')"
                return BackendResponse(
                    code=code,
                    raw_text=code,
                    model="mock",
                    backend=self.name,
                )

        backend = FailingThenSelfDebugBackend()
        rows = evaluate_llm_generation(
            tasks=[self.task],
            cases=[self.case],
            retriever=self.retriever,
            environments=[],
            backend=backend,
            strategies=(VERSION_FILTERED_SELF_DEBUG_REPAIR_LLM,),
            top_k=2,
            use_current_python=True,
        )
        row = rows[0]
        self.assertEqual(row.strategy, VERSION_FILTERED_SELF_DEBUG_REPAIR_LLM)
        self.assertTrue(row.repair_attempted)
        self.assertTrue(row.repair_success)
        self.assertEqual(row.repair_prompt.retrieved_chunk_ids, ("new",))
        self.assertIn("Validation result:", row.repair_prompt.user)
        self.assertNotIn("Failure-type repair plan:", row.repair_prompt.user)

    def test_stale_guard_repair_retries_stale_repair_output(self):
        class StaleThenGuardBackend:
            name = "stale-then-guard"

            def __init__(self):
                self.calls = 0

            def generate(self, prompt, task, case=None):
                del task, case
                self.calls += 1
                if prompt.strategy == VERSION_FILTERED_RAG_LLM:
                    code = "raise RuntimeError('initial failure')"
                elif self.calls == 2:
                    code = "old_api()\nprint('still stale')"
                else:
                    self.stale_guard_prompt = prompt
                    code = "print('compatible')"
                return BackendResponse(
                    code=code,
                    raw_text=code,
                    model="test-model",
                    backend=self.name,
                )

        backend = StaleThenGuardBackend()
        failing_case = ValidationCase(
            task_id="toy",
            package="pkg",
            target_version="2.0",
            compatible_code="print('compatible')",
            stale_code="old_api()\nraise RuntimeError('stale')",
        )
        rows = evaluate_llm_generation(
            tasks=[self.task],
            cases=[failing_case],
            retriever=self.retriever,
            environments=[],
            backend=backend,
            strategies=(VERSION_FILTERED_CLASSIFIED_STALE_GUARD_REPAIR_LLM,),
            top_k=2,
            use_current_python=True,
        )
        row = rows[0]
        self.assertEqual(row.strategy, VERSION_FILTERED_CLASSIFIED_STALE_GUARD_REPAIR_LLM)
        self.assertTrue(row.repair_attempted)
        self.assertTrue(row.stale_guard_triggered)
        self.assertTrue(row.repair_success)
        self.assertTrue(row.passed)
        self.assertFalse(row.stale_api_used)
        self.assertIn("stale-api-symbol", row.stale_guard_prompt.user)
        self.assertIn("old_api()", row.stale_guard_prompt.previous_code)
        self.assertEqual(backend.calls, 3)

    def test_select_repair_keeps_first_passing_stale_free_candidate(self):
        class PassingRepairThenStaleGuardBackend:
            name = "passing-repair-then-stale-guard"

            def __init__(self):
                self.calls = 0

            def generate(self, prompt, task, case=None):
                del task, case
                self.calls += 1
                if prompt.strategy == VERSION_FILTERED_RAG_LLM:
                    code = "raise RuntimeError('initial failure')"
                else:
                    code = "print('compatible')"
                return BackendResponse(
                    code=code,
                    raw_text=code,
                    model="test-model",
                    backend=self.name,
                )

        backend = PassingRepairThenStaleGuardBackend()
        failing_case = ValidationCase(
            task_id="toy",
            package="pkg",
            target_version="2.0",
            compatible_code="print('compatible')",
            stale_code="old_api()\nraise RuntimeError('stale')",
        )
        rows = evaluate_llm_generation(
            tasks=[self.task],
            cases=[failing_case],
            retriever=self.retriever,
            environments=[],
            backend=backend,
            strategies=(VERSION_FILTERED_CLASSIFIED_SELECT_REPAIR_LLM,),
            top_k=2,
            use_current_python=True,
        )
        row = rows[0]
        self.assertEqual(row.strategy, VERSION_FILTERED_CLASSIFIED_SELECT_REPAIR_LLM)
        self.assertTrue(row.repair_attempted)
        self.assertFalse(row.stale_guard_triggered)
        self.assertEqual(row.selected_candidate, "repair")
        self.assertTrue(row.repair_success)
        self.assertTrue(row.passed)
        self.assertFalse(row.stale_api_used)
        self.assertEqual(backend.calls, 2)

    def test_select_repair_rejects_stale_guard_when_no_candidate_is_safe(self):
        class AlwaysUnsafeBackend:
            name = "always-unsafe"

            def __init__(self):
                self.calls = 0

            def generate(self, prompt, task, case=None):
                del task, case
                self.calls += 1
                if prompt.strategy == VERSION_FILTERED_RAG_LLM:
                    code = "raise RuntimeError('initial failure')"
                else:
                    code = "old_api()\nraise RuntimeError('unsafe')"
                return BackendResponse(
                    code=code,
                    raw_text=code,
                    model="test-model",
                    backend=self.name,
                )

        backend = AlwaysUnsafeBackend()
        failing_case = ValidationCase(
            task_id="toy",
            package="pkg",
            target_version="2.0",
            compatible_code="print('compatible')",
            stale_code="old_api()\nraise RuntimeError('stale')",
        )
        rows = evaluate_llm_generation(
            tasks=[self.task],
            cases=[failing_case],
            retriever=self.retriever,
            environments=[],
            backend=backend,
            strategies=(VERSION_FILTERED_CLASSIFIED_SELECT_REPAIR_LLM,),
            top_k=2,
            use_current_python=True,
        )
        row = rows[0]
        self.assertTrue(row.stale_guard_triggered)
        self.assertEqual(row.selected_candidate, "initial")
        self.assertFalse(row.repair_success)
        self.assertFalse(row.passed)
        self.assertFalse(row.stale_api_used)
        self.assertEqual(backend.calls, 3)

    def test_task_specific_repair_prompt_includes_structured_hints(self):
        task = Task(
            task_id="pydantic-v2-model-validator",
            package="pydantic",
            target_version="2.5",
            query="Write a model validator.",
            expected_symbols=("model_validator",),
            forbidden_symbols=("root_validator",),
        )
        prompt = build_repair_prompt(
            task=task,
            retriever=self.retriever,
            previous_code="from pydantic import model_validator\nclass User:\n    pass",
            validation_stdout="",
            validation_stderr="TypeError: User() takes no arguments",
            stale_api_used=False,
            strategy=VERSION_FILTERED_REPAIR_LLM,
            retrieval_strategy=VERSION_FILTERED_RAG_LLM,
        )
        self.assertIn("Structured repair hints:", prompt.user)
        self.assertIn("Define a BaseModel subclass", prompt.user)
        self.assertIn("model_copy", prompt.user)
        self.assertIn("return self", prompt.user)

    def test_sqlalchemy_repair_prompt_includes_package_hints(self):
        task = Task(
            task_id="sqlalchemy-v2-mapped-column",
            package="sqlalchemy",
            target_version="2.0",
            query="Write a SQLAlchemy 2 typed ORM mapping.",
            expected_symbols=("DeclarativeBase", "Mapped", "mapped_column"),
            forbidden_symbols=("declarative_base",),
        )
        prompt = build_repair_prompt(
            task=task,
            retriever=self.retriever,
            previous_code="from sqlalchemy.ext.declarative import DeclarativeBase",
            validation_stdout="",
            validation_stderr="ImportError: cannot import name 'DeclarativeBase'",
            stale_api_used=False,
            strategy=VERSION_FILTERED_REPAIR_LLM,
            retrieval_strategy=VERSION_FILTERED_RAG_LLM,
        )
        self.assertIn("Structured repair hints:", prompt.user)
        self.assertIn("sqlite:///:memory:", prompt.user)
        self.assertIn("URL.create('sqlite'", prompt.user)
        self.assertIn("DeclarativeBase", prompt.user)
        self.assertIn("Mapped", prompt.user)
        self.assertIn("mapped_column", prompt.user)
        self.assertIn("text('select 42 as value')", prompt.user)

    def test_sklearn_repair_prompt_includes_package_hints(self):
        task = Task(
            task_id="sklearn-v14-set-output-pandas",
            package="scikit-learn",
            target_version="1.4",
            query="Use set_output to return a pandas DataFrame.",
            expected_symbols=("set_output",),
            forbidden_symbols=(),
        )
        prompt = build_repair_prompt(
            task=task,
            retriever=self.retriever,
            previous_code="from sklearn.preprocessing import StandardScaler\nStandardScaler().set_output(transform='pandas')",
            validation_stdout="",
            validation_stderr="AttributeError: 'numpy.ndarray' object has no attribute 'columns'",
            stale_api_used=False,
            strategy=VERSION_FILTERED_REPAIR_LLM,
            retrieval_strategy=VERSION_FILTERED_RAG_LLM,
        )
        self.assertIn("Structured repair hints:", prompt.user)
        self.assertIn("set_output(transform='pandas')", prompt.user)
        self.assertIn("fit_transform", prompt.user)
        self.assertIn("sparse_output=False", prompt.user)
        self.assertIn("NumPy ndarray", prompt.user)
        self.assertIn("response_method='predict_proba'", prompt.user)

    def test_classified_repair_prompt_includes_specific_categories(self):
        task = Task(
            task_id="fastapi-new-query-pattern",
            package="fastapi",
            target_version="0.115",
            query="Write a FastAPI query parameter with a pattern constraint.",
            expected_symbols=("Query", "pattern"),
            forbidden_symbols=("regex",),
        )
        prompt = build_repair_prompt(
            task=task,
            retriever=self.retriever,
            previous_code="from fastapi import FastAPI, Query, Annotated\nimport pytest",
            validation_stdout="",
            validation_stderr="ImportError: cannot import name 'Annotated' from 'fastapi'\nModuleNotFoundError: No module named 'pytest'",
            stale_api_used=False,
            strategy=VERSION_FILTERED_CLASSIFIED_REPAIR_LLM,
            retrieval_strategy=VERSION_FILTERED_RAG_LLM,
        )
        self.assertIn("Failure-type repair plan:", prompt.user)
        self.assertIn("import-error", prompt.user)
        self.assertIn("missing-module", prompt.user)
        self.assertIn("test-framework-leak", prompt.user)
        self.assertIn("Remove pytest", prompt.user)
        self.assertIn("Import Annotated from typing", prompt.user)

    def test_classified_repair_prompt_reinforces_stale_argument_removal(self):
        task = Task(
            task_id="sklearn-v14-make-scorer-response-method",
            package="scikit-learn",
            target_version="1.4",
            query="Create a scikit-learn scorer that uses predict_proba in the target environment.",
            expected_symbols=("make_scorer", "response_method"),
            forbidden_symbols=("needs_proba",),
        )
        prompt = build_repair_prompt(
            task=task,
            retriever=self.retriever,
            previous_code="make_scorer(None, needs_proba=True, response_method='predict_proba')",
            validation_stdout="",
            validation_stderr="InvalidParameterError: The 'score_func' parameter of make_scorer must be a callable. Got None instead.",
            stale_api_used=True,
            strategy=VERSION_FILTERED_CLASSIFIED_REPAIR_LLM,
            retrieval_strategy=VERSION_FILTERED_RAG_LLM,
        )
        self.assertIn("stale-api-symbol", prompt.user)
        self.assertIn("value-or-parameter-error", prompt.user)
        self.assertIn("Forbidden symbols must be absent", prompt.user)
        self.assertIn("remove the old form", prompt.user)
        self.assertIn("do not combine deprecated and replacement parameters", prompt.user)

    def test_repair_prompt_truncates_large_feedback_fields(self):
        prompt = build_repair_prompt(
            task=self.task,
            retriever=self.retriever,
            previous_code="x = 1\n" * 2000,
            validation_stdout="out\n" * 2000,
            validation_stderr="err\n" * 3000,
            stale_api_used=False,
            strategy=VERSION_FILTERED_CLASSIFIED_SELECT_REPAIR_LLM,
            retrieval_strategy=VERSION_FILTERED_RAG_LLM,
        )
        self.assertIn("[truncated", prompt.user)
        self.assertLess(len(prompt.user), 20000)

    def test_limit_per_package_keeps_first_n_tasks(self):
        tasks = [
            Task(f"p-{i}", "pkg-a", "1", "q", ()) for i in range(3)
        ] + [
            Task(f"q-{i}", "pkg-b", "1", "q", ()) for i in range(3)
        ]
        selected = _limit_per_package(tasks, 2)
        self.assertEqual([task.task_id for task in selected], ["p-0", "p-1", "q-0", "q-1"])

    def test_resume_trace_skips_completed_pairs_and_appends(self):
        second_task = Task(
            task_id="toy-2",
            package="pkg",
            target_version="2.0",
            query="Use the current API.",
            expected_symbols=("new_api",),
            forbidden_symbols=("old_api",),
        )
        second_case = ValidationCase(
            task_id="toy-2",
            package="pkg",
            target_version="2.0",
            compatible_code="print('compatible-2')",
            stale_code="old_api()\nraise RuntimeError('stale')",
        )
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.jsonl"
            evaluate_llm_generation(
                tasks=[self.task],
                cases=[self.case, second_case],
                retriever=self.retriever,
                environments=[],
                backend=DeterministicBackend(),
                strategies=(VERSION_FILTERED_RAG_LLM,),
                use_current_python=True,
                trace_path=trace,
            )
            completed = _load_completed_pairs(trace)
            self.assertEqual(completed, {(VERSION_FILTERED_RAG_LLM, "toy")})
            evaluate_llm_generation(
                tasks=[self.task, second_task],
                cases=[self.case, second_case],
                retriever=self.retriever,
                environments=[],
                backend=DeterministicBackend(),
                strategies=(VERSION_FILTERED_RAG_LLM,),
                use_current_python=True,
                trace_path=trace,
                skip_completed=completed,
                trace_append=True,
            )
            traces = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["task_id"] for row in traces], ["toy", "toy-2"])


if __name__ == "__main__":
    unittest.main()
