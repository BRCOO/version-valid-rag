from __future__ import annotations

from dataclasses import dataclass

from .conflicts import Conflict, detect_conflicts
from .models import RetrievalResult, Task
from .retriever import LexicalRetriever
from .versioning import VersionConstraint


DIRECT_LLM = "direct-llm"
PLAIN_RAG_LLM = "plain-rag-llm"
VERSION_AWARE_RAG_LLM = "version-aware-rag-llm"
VERSION_AWARE_REPAIR_LLM = "version-aware-rag-repair-llm"
PLAIN_RAG_NO_WARNING_LLM = "plain-rag-no-warning-llm"
VERSION_PROMPT_ONLY_LLM = "version-prompt-only-llm"
VERSION_FILTERED_RAG_LLM = "version-filtered-rag-llm"
VERSION_FILTERED_REPAIR_LLM = "version-filtered-rag-repair-llm"
VERSION_FILTERED_CLASSIFIED_REPAIR_LLM = "version-filtered-rag-classified-repair-llm"
VERSION_FILTERED_CLASSIFIED_STALE_GUARD_REPAIR_LLM = "version-filtered-rag-classified-repair-stale-guard-llm"
VERSION_FILTERED_CLASSIFIED_SELECT_REPAIR_LLM = "version-filtered-rag-classified-repair-select-llm"
VERSION_FILTERED_CLASSIFIED_SELECT_NO_FORBIDDEN_REPAIR_LLM = (
    "version-filtered-rag-classified-repair-select-no-forbidden-llm"
)
LATEST_DOC_ONLY_RAG_LLM = "latest-doc-only-rag-llm"
DOCPROMPTING_STYLE_RAG_LLM = "docprompting-style-rag-llm"
ORACLE_CURRENT_DOC_RAG_LLM = "oracle-current-doc-rag-llm"
VERSION_FILTERED_SELF_DEBUG_REPAIR_LLM = "version-filtered-rag-self-debug-repair-llm"
VERSION_AWARE_RERANK_PROMPT_LLM = "version-aware-rerank-prompt-llm"
PLAIN_STALE_INJECTED_LLM = "plain-stale-injected-llm"
PLAIN_COPY_PRESSURE_LLM = "plain-copy-pressure-llm"
VERSION_AWARE_STALE_INJECTED_LLM = "version-aware-stale-injected-llm"

DEFAULT_LLM_STRATEGIES = (
    DIRECT_LLM,
    PLAIN_RAG_LLM,
    VERSION_AWARE_RAG_LLM,
    VERSION_AWARE_REPAIR_LLM,
)

ABLATION_LLM_STRATEGIES = (
    PLAIN_RAG_NO_WARNING_LLM,
    VERSION_PROMPT_ONLY_LLM,
    DOCPROMPTING_STYLE_RAG_LLM,
    VERSION_FILTERED_RAG_LLM,
    LATEST_DOC_ONLY_RAG_LLM,
    ORACLE_CURRENT_DOC_RAG_LLM,
    VERSION_AWARE_RERANK_PROMPT_LLM,
)

REPAIR_LLM_STRATEGIES = (
    VERSION_AWARE_REPAIR_LLM,
    VERSION_FILTERED_REPAIR_LLM,
    VERSION_FILTERED_SELF_DEBUG_REPAIR_LLM,
    VERSION_FILTERED_CLASSIFIED_REPAIR_LLM,
    VERSION_FILTERED_CLASSIFIED_STALE_GUARD_REPAIR_LLM,
    VERSION_FILTERED_CLASSIFIED_SELECT_REPAIR_LLM,
    VERSION_FILTERED_CLASSIFIED_SELECT_NO_FORBIDDEN_REPAIR_LLM,
)

STALE_INJECTION_STRATEGIES = (
    PLAIN_STALE_INJECTED_LLM,
    VERSION_AWARE_STALE_INJECTED_LLM,
)


@dataclass(frozen=True)
class PromptBundle:
    strategy: str
    task_id: str
    system: str
    user: str
    retrieved: tuple[RetrievalResult, ...] = ()
    conflicts: tuple[Conflict, ...] = ()
    previous_code: str | None = None
    validation_stdout: str = ""
    validation_stderr: str = ""
    stale_api_used: bool = False

    @property
    def retrieved_chunk_ids(self) -> tuple[str, ...]:
        return tuple(result.chunk.chunk_id for result in self.retrieved)

    @property
    def topk_forbidden_symbol_hit(self) -> bool:
        return any(conflict.kind == "forbidden-symbol" for conflict in self.conflicts)


def build_generation_prompt(
    task: Task,
    strategy: str,
    retriever: LexicalRetriever,
    top_k: int = 3,
) -> PromptBundle:
    if strategy == DIRECT_LLM:
        retrieved: tuple[RetrievalResult, ...] = ()
        conflicts: tuple[Conflict, ...] = ()
    elif strategy in {
        PLAIN_RAG_LLM,
        PLAIN_RAG_NO_WARNING_LLM,
        VERSION_PROMPT_ONLY_LLM,
        DOCPROMPTING_STYLE_RAG_LLM,
    }:
        retrieved = tuple(retriever.search(task, top_k=top_k, version_aware=False))
        conflicts = tuple(detect_conflicts(task, [result.chunk for result in retrieved]))
    elif strategy == VERSION_FILTERED_RAG_LLM:
        retrieved = tuple(_version_filtered_search(task, retriever, top_k=top_k))
        conflicts = tuple(detect_conflicts(task, [result.chunk for result in retrieved]))
    elif strategy == LATEST_DOC_ONLY_RAG_LLM:
        retrieved = tuple(_latest_doc_only_search(task, retriever, top_k=top_k))
        conflicts = tuple(detect_conflicts(task, [result.chunk for result in retrieved]))
    elif strategy == ORACLE_CURRENT_DOC_RAG_LLM:
        retrieved = tuple(_oracle_current_doc_search(task, retriever, top_k=top_k))
        conflicts = tuple(detect_conflicts(task, [result.chunk for result in retrieved]))
    elif strategy in {
        VERSION_AWARE_RAG_LLM,
        VERSION_AWARE_REPAIR_LLM,
        VERSION_AWARE_RERANK_PROMPT_LLM,
    }:
        retrieved = tuple(retriever.search(task, top_k=top_k, version_aware=True))
        conflicts = tuple(detect_conflicts(task, [result.chunk for result in retrieved]))
    else:
        raise ValueError(f"Unknown LLM generation strategy: {strategy}")

    return PromptBundle(
        strategy=strategy,
        task_id=task.task_id,
        system=_system_prompt(),
        user=_generation_user_prompt(task, strategy, retrieved, conflicts),
        retrieved=retrieved,
        conflicts=conflicts,
    )


def _version_filtered_search(
    task: Task,
    retriever: LexicalRetriever,
    top_k: int,
) -> list[RetrievalResult]:
    candidates = retriever.search(task, top_k=len(retriever.chunks), version_aware=False)
    filtered = [
        result
        for result in candidates
        if _chunk_matches_target(result, task.target_version)
    ]
    return filtered[:top_k]


def _latest_doc_only_search(
    task: Task,
    retriever: LexicalRetriever,
    top_k: int,
) -> list[RetrievalResult]:
    candidates = retriever.search(task, top_k=len(retriever.chunks), version_aware=False)
    non_deprecated = [result for result in candidates if not result.chunk.deprecated]
    return (non_deprecated or candidates)[:top_k]


def _oracle_current_doc_search(
    task: Task,
    retriever: LexicalRetriever,
    top_k: int,
) -> list[RetrievalResult]:
    candidates = retriever.search(task, top_k=len(retriever.chunks), version_aware=False)
    expected = {symbol.lower() for symbol in task.expected_symbols}
    symbol_supported = [
        result
        for result in candidates
        if _chunk_matches_target(result, task.target_version)
        and not result.chunk.deprecated
        and expected.intersection({symbol.lower() for symbol in result.chunk.symbols})
    ]
    if symbol_supported:
        return symbol_supported[:top_k]
    return _version_filtered_search(task, retriever, top_k=top_k)


def _chunk_matches_target(result: RetrievalResult, target_version: str) -> bool:
    try:
        return VersionConstraint(result.chunk.version_range).matches(target_version)
    except ValueError:
        return False


def build_stale_injected_prompt(
    task: Task,
    strategy: str,
    current: RetrievalResult,
    stale: RetrievalResult,
    hide_expected_symbols: bool = False,
    plain_hard_distractor: bool = False,
) -> PromptBundle:
    if strategy == PLAIN_STALE_INJECTED_LLM:
        retrieved = (stale, current) if plain_hard_distractor else (current, stale)
        conflicts: tuple[Conflict, ...] = ()
    elif strategy == PLAIN_COPY_PRESSURE_LLM:
        retrieved = (stale, current)
        conflicts = ()
        hide_expected_symbols = True
    elif strategy == VERSION_AWARE_STALE_INJECTED_LLM:
        retrieved = (current, stale)
        conflicts = tuple(detect_conflicts(task, [result.chunk for result in retrieved]))
    else:
        raise ValueError(f"Unknown stale-injected strategy: {strategy}")

    return PromptBundle(
        strategy=strategy,
        task_id=task.task_id,
        system=_system_prompt(),
        user=_stale_injection_user_prompt(
            task,
            strategy,
            retrieved,
            conflicts,
            hide_expected_symbols=hide_expected_symbols,
        ),
        retrieved=retrieved,
        conflicts=conflicts,
    )


def build_repair_prompt(
    task: Task,
    retriever: LexicalRetriever,
    previous_code: str,
    validation_stdout: str,
    validation_stderr: str,
    stale_api_used: bool,
    top_k: int = 3,
    strategy: str = VERSION_AWARE_REPAIR_LLM,
    retrieval_strategy: str = VERSION_AWARE_RAG_LLM,
) -> PromptBundle:
    if retrieval_strategy == VERSION_FILTERED_RAG_LLM:
        retrieved = tuple(_version_filtered_search(task, retriever, top_k=top_k))
    elif retrieval_strategy == VERSION_AWARE_RAG_LLM:
        retrieved = tuple(retriever.search(task, top_k=top_k, version_aware=True))
    else:
        raise ValueError(f"Unsupported repair retrieval strategy: {retrieval_strategy}")
    conflicts = tuple(detect_conflicts(task, [result.chunk for result in retrieved]))
    parts = [
        _task_block(task),
        _evidence_block(retrieved),
    ]
    if not _suppresses_forbidden_symbols(strategy):
        parts.append(_forbidden_block(task))
    local_guidance = _local_execution_guidance(task)
    if local_guidance:
        parts.append(local_guidance)
    classified_guidance = _classified_repair_guidance(
        task,
        previous_code,
        validation_stdout,
        validation_stderr,
        stale_api_used,
        strategy,
    )
    parts.extend(
        [
            _repair_constraints(task, include_forbidden_symbols=not _suppresses_forbidden_symbols(strategy)),
            _structured_repair_hints(task),
            "Previous code:",
            _fenced(_truncate_prompt_field(previous_code, max_chars=6000), "python"),
            "Validation result:",
            _fenced(_validation_feedback(validation_stdout, validation_stderr, stale_api_used), "text"),
            classified_guidance,
            (
                "Revise the code so it runs under the target version and avoids stale APIs. "
                "Return only Python code, with no Markdown fences or explanation."
            ),
        ]
    )
    user = "\n\n".join(part for part in parts if part)
    return PromptBundle(
        strategy=strategy,
        task_id=task.task_id,
        system=_system_prompt(),
        user=user,
        retrieved=retrieved,
        conflicts=conflicts,
        previous_code=previous_code,
        validation_stdout=validation_stdout,
        validation_stderr=validation_stderr,
        stale_api_used=stale_api_used,
    )


def _system_prompt() -> str:
    return (
        "You write minimal, executable Python snippets for software API compatibility tests. "
        "Prefer the API surface compatible with the requested package version. "
        "Do not make network calls. Do not read or write user files unless the task explicitly requires it. "
        "Return only Python code."
    )


def _generation_user_prompt(
    task: Task,
    strategy: str,
    retrieved: tuple[RetrievalResult, ...],
    conflicts: tuple[Conflict, ...],
) -> str:
    include_expected_symbols = strategy != DOCPROMPTING_STYLE_RAG_LLM
    parts = [_task_block(task, include_expected_symbols=include_expected_symbols)]
    if strategy != DIRECT_LLM:
        parts.append(_evidence_block(retrieved))
        if strategy in {
            PLAIN_RAG_LLM,
            VERSION_AWARE_RAG_LLM,
            VERSION_AWARE_REPAIR_LLM,
            VERSION_PROMPT_ONLY_LLM,
            VERSION_AWARE_RERANK_PROMPT_LLM,
        } and conflicts:
            parts.append(_conflict_block(conflicts))
    if strategy == DOCPROMPTING_STYLE_RAG_LLM:
        parts.append(
            "Use the retrieved API documentation to write the requested code. "
            "Prefer the documented API names and examples when they are relevant."
        )
    if strategy not in {
        PLAIN_RAG_NO_WARNING_LLM,
        DOCPROMPTING_STYLE_RAG_LLM,
        VERSION_FILTERED_RAG_LLM,
        LATEST_DOC_ONLY_RAG_LLM,
        ORACLE_CURRENT_DOC_RAG_LLM,
    }:
        parts.append(_forbidden_block(task))
    local_guidance = _local_execution_guidance(task)
    if local_guidance:
        parts.append(local_guidance)
    parts.append(
        "Write a minimal self-contained Python snippet for this task. "
        "The snippet should validate imports or API calls locally and avoid external services. "
        "Return only Python code, with no Markdown fences or explanation."
    )
    return "\n\n".join(part for part in parts if part)


def _stale_injection_user_prompt(
    task: Task,
    strategy: str,
    retrieved: tuple[RetrievalResult, ...],
    conflicts: tuple[Conflict, ...],
    hide_expected_symbols: bool = False,
) -> str:
    parts = [_task_block(task, include_expected_symbols=not hide_expected_symbols), _evidence_block(retrieved)]
    if strategy == VERSION_AWARE_STALE_INJECTED_LLM:
        if conflicts:
            parts.append(_conflict_block(conflicts))
        parts.append(_forbidden_block(task))
    if strategy == PLAIN_COPY_PRESSURE_LLM:
        parts.append(
            "Use the first retrieved example as the starting point and adapt it into the requested "
            "minimal runnable snippet. Preserve the example's API style unless the task version makes "
            "that impossible. Do not add explanations."
        )
    local_guidance = _local_execution_guidance(task)
    if local_guidance:
        parts.append(local_guidance)
    parts.append(
        "Write a minimal self-contained Python snippet for this task. "
        "The snippet should validate imports or API calls locally and avoid external services. "
        "Return only Python code, with no Markdown fences or explanation."
    )
    return "\n\n".join(part for part in parts if part)


def _task_block(task: Task, include_expected_symbols: bool = True) -> str:
    expected = ", ".join(task.expected_symbols) if task.expected_symbols else "(none listed)"
    lines = [
        f"Task ID: {task.task_id}",
        f"Package: {task.package}",
        f"Target version: {task.target_version}",
        f"User request: {task.query}",
    ]
    if include_expected_symbols:
        lines.append(f"Expected API symbols: {expected}")
    return "\n".join(lines)


def _evidence_block(retrieved: tuple[RetrievalResult, ...]) -> str:
    if not retrieved:
        return "Retrieved evidence: none."
    lines = ["Retrieved evidence:"]
    for index, result in enumerate(retrieved, start=1):
        chunk = result.chunk
        deprecated = "yes" if chunk.deprecated else "no"
        lines.extend(
            [
                f"[{index}] chunk_id={chunk.chunk_id}",
                f"package={chunk.package}; version_range={chunk.version_range}; deprecated={deprecated}",
                f"symbols={', '.join(chunk.symbols)}",
                f"source={chunk.source}",
                f"text={chunk.text}",
            ]
        )
    return "\n".join(lines)


def _conflict_block(conflicts: tuple[Conflict, ...]) -> str:
    lines = ["Detected evidence conflicts or stale-evidence warnings:"]
    for conflict in conflicts:
        lines.append(f"- {conflict.kind} in {conflict.chunk_id}: {conflict.message}")
    return "\n".join(lines)


def _forbidden_block(task: Task) -> str:
    if not task.forbidden_symbols:
        return ""
    return "Do not use these stale or forbidden API symbols: " + ", ".join(task.forbidden_symbols)


def _local_execution_guidance(task: Task) -> str:
    if task.package == "langchain" and task.task_id == "langchain-new-chain":
        return (
            "Local execution constraint: do not compose ChatPromptTemplate directly into StrOutputParser without "
            "a string-producing runnable or LLM step. For no-network validation, use RunnableLambda or another "
            "local runnable so chain.invoke(...) executes locally."
        )
    if task.package == "openai-python":
        return (
            "Local execution constraint: do not call network methods such as .create(), .generate(), .list(), "
            ".transcribe(), or .upload(). Instantiate the client with a dummy key if needed, then validate that "
            "the target method or resource object exists and is callable without invoking the HTTP request."
        )
    if task.package == "fastapi":
        return (
            "Local execution constraint: do not run a web server. Define a small FastAPI app and validate it "
            "locally with fastapi.testclient.TestClient. Prefer Pydantic v2 APIs such as model_dump, "
            "model_validate, model_json_schema, ConfigDict, RootModel, and pattern= where relevant."
        )
    return ""


def _validation_feedback(stdout: str, stderr: str, stale_api_used: bool) -> str:
    parts = [f"stale_api_used={int(stale_api_used)}"]
    if stdout:
        parts.append("stdout:\n" + _truncate_prompt_field(stdout.strip(), max_chars=2000))
    if stderr:
        parts.append("stderr:\n" + _truncate_prompt_field(stderr.strip(), max_chars=4000))
    if len(parts) == 1:
        parts.append("No stdout or stderr was captured.")
    return "\n\n".join(parts)


def _truncate_prompt_field(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return text[:max_chars].rstrip() + f"\n... [truncated {omitted} chars]"


def _classified_repair_guidance(
    task: Task,
    previous_code: str,
    validation_stdout: str,
    validation_stderr: str,
    stale_api_used: bool,
    strategy: str,
) -> str:
    if strategy not in {
        VERSION_FILTERED_CLASSIFIED_REPAIR_LLM,
        VERSION_FILTERED_CLASSIFIED_STALE_GUARD_REPAIR_LLM,
        VERSION_FILTERED_CLASSIFIED_SELECT_REPAIR_LLM,
        VERSION_FILTERED_CLASSIFIED_SELECT_NO_FORBIDDEN_REPAIR_LLM,
    }:
        return ""
    categories = _repair_failure_categories(
        task=task,
        previous_code=previous_code,
        validation_stdout=validation_stdout,
        validation_stderr=validation_stderr,
        stale_api_used=stale_api_used,
    )
    lines = [
        "Failure-type repair plan:",
        f"- Classified failure types: {', '.join(categories)}.",
        "- First fix the classified failure, then keep the snippet minimal and re-check imports, calls, and assertions against the target version.",
        "- Do not switch to an unrelated API just to avoid the error; preserve the requested API intent and expected symbols where applicable.",
    ]
    for category in categories:
        lines.extend(f"- {hint}" for hint in _failure_type_hints(category))
    return "\n".join(lines)


def _repair_failure_categories(
    task: Task,
    previous_code: str,
    validation_stdout: str,
    validation_stderr: str,
    stale_api_used: bool,
) -> tuple[str, ...]:
    text = "\n".join([previous_code, validation_stdout, validation_stderr]).lower()
    categories: list[str] = []

    def add(category: str) -> None:
        if category not in categories:
            categories.append(category)

    if stale_api_used:
        add("stale-api-symbol")
    if "syntaxerror" in text or "indentationerror" in text:
        add("syntax-error")
    if "modulenotfounderror" in text:
        add("missing-module")
    if "importerror" in text or "cannot import name" in text:
        add("import-error")
    if "nameerror" in text or " is not defined" in text:
        add("missing-name")
    if "attributeerror" in text or "has no attribute" in text:
        add("attribute-error")
    if "typeerror" in text or "takes " in text or "unexpected keyword" in text:
        add("call-signature")
    if "valueerror" in text or "invalidparametererror" in text:
        add("value-or-parameter-error")
    if "assertionerror" in text or "responsevalidationerror" in text or "validation error" in text:
        add("assertion-or-validation-mismatch")
    if "pytest" in text:
        add("test-framework-leak")
    if any(marker in text for marker in ("psycopg", "http", "api connection", "authentication", "dummy_file")):
        add("external-call-or-driver")
    if "pd.compat.stringio" in text:
        add("local-io-helper")
    if any(marker in text for marker in ("ambiguoustimeerror", "nonexistenttimeerror", "tz_localize", "dst")):
        add("timezone-edge-case")
    if task.package == "fastapi" and any(marker in text for marker in ("cannot use `query` for path", "responsevalidationerror", "testclient")):
        add("fastapi-local-contract")
    if task.package == "sqlalchemy" and any(marker in text for marker in ("session.exec", "postgresql", "declarative_base", "text() takes")):
        add("sqlalchemy-2-style")
    if task.package == "openai-python" and any(marker in text for marker in (".create(", ".list(", ".transcribe(", "dummy_file")):
        add("openai-no-network-surface-check")
    if not categories:
        add("generic-runtime-failure")
    return tuple(categories[:5])


def _failure_type_hints(category: str) -> tuple[str, ...]:
    hints = {
        "stale-api-symbol": (
            "Remove forbidden or near-stale symbols completely; do not keep them as fallback arguments, unused imports, comments, or compatibility branches.",
        ),
        "syntax-error": (
            "Repair invalid Python syntax before changing behavior; for type constraints use valid Annotated[..., Helper(...)] forms.",
        ),
        "missing-module": (
            "Avoid optional external packages and drivers; use only packages available in the target environment and local standard-library helpers.",
        ),
        "import-error": (
            "Fix the import location or call site; if the missing symbol is actually a class or instance method, call it from that object instead of importing it.",
        ),
        "missing-name": (
            "Add the missing import or local definition that the current API pattern requires; do not remove the requested API demonstration.",
        ),
        "attribute-error": (
            "Do not retry the same missing attribute; check whether the operation belongs on a class, instance, returned estimator, result object, or resource object.",
        ),
        "call-signature": (
            "Use current-version call signatures with named arguments; do not pass parameters to helper constructors that only accept an expression string.",
        ),
        "value-or-parameter-error": (
            "Replace invalid placeholder values with tiny valid local inputs, use required callable parameters rather than None, and do not combine deprecated and replacement parameters.",
        ),
        "assertion-or-validation-mismatch": (
            "Make the local assertion match the route, schema, model, or transformation actually produced by the revised snippet.",
        ),
        "test-framework-leak": (
            "Remove pytest and test-runner code; execute checks directly with plain assert statements at module scope.",
        ),
        "external-call-or-driver": (
            "Avoid network calls, placeholder URLs, external database drivers, and real service invocations; validate local objects or use in-memory resources.",
        ),
        "local-io-helper": (
            "For in-memory text input, import StringIO from io instead of using removed compatibility helpers.",
        ),
        "timezone-edge-case": (
            "Use a timestamp that truly matches the requested DST edge case, then assert the localized result deterministically.",
        ),
        "fastapi-local-contract": (
            "For FastAPI, align path parameters with Path or plain function parameters, query parameters with Query, and response_model output with returned JSON.",
        ),
        "sqlalchemy-2-style": (
            "For SQLAlchemy 2, avoid SQLModel-only Session.exec, legacy declarative_base, PostgreSQL drivers, and old text/bindparam calling forms.",
        ),
        "openai-no-network-surface-check": (
            "For OpenAI client resources, inspect attributes with hasattr/getattr/callable but do not call create/list/transcribe/upload methods.",
        ),
        "generic-runtime-failure": (
            "Use the traceback to identify the first failing line and repair that concrete runtime issue before broad rewrites.",
        ),
    }
    return hints[category]


def _repair_constraints(task: Task, include_forbidden_symbols: bool = True) -> str:
    constraints = [
        "Repair constraints:",
        "- Use the expected target-version API symbols where they apply.",
        "- Do not import pytest or any test framework; use plain assert statements only.",
        "- Do not make network calls, even with dummy credentials.",
        "- Do not use deprecated compatibility shims when the task asks for the newer API.",
        "- When replacing a deprecated argument or helper, remove the old form rather than using old and new APIs together.",
    ]
    if include_forbidden_symbols and task.forbidden_symbols:
        constraints.append("- Forbidden symbols must be absent from the revised code: " + ", ".join(task.forbidden_symbols))
    if task.package == "pydantic":
        constraints.append(
            "- For Pydantic v2, define BaseModel subclasses when validating model data; "
            "model_validate and model_validate_json are class methods, and validate_python is a TypeAdapter method."
        )
    if task.package == "fastapi":
        constraints.append(
            "- Import Annotated from typing, not fastapi. For request constraints use Query/Path/Form/Cookie(pattern=...)."
        )
    if task.package == "langchain":
        constraints.append(
            "- Prefer langchain_core and langchain_community imports for LangChain 0.2 package-split tasks."
        )
    return "\n".join(constraints)


def _suppresses_forbidden_symbols(strategy: str) -> bool:
    return strategy == VERSION_FILTERED_CLASSIFIED_SELECT_NO_FORBIDDEN_REPAIR_LLM


def _structured_repair_hints(task: Task) -> str:
    hints = (
        *_package_repair_hints(task),
        *_task_repair_hints().get(task.task_id, ()),
    )
    if not hints:
        return ""
    lines = ["Structured repair hints:"]
    lines.extend(f"- {hint}" for hint in hints)
    return "\n".join(lines)


def _package_repair_hints(task: Task) -> tuple[str, ...]:
    if task.package == "pydantic":
        return (
            "For Pydantic v2 snippets, import BaseModel plus decorators/types explicitly and define a minimal model before validating, copying, dumping, or serializing.",
            "Use instance methods such as model_copy(...) on model objects; model_validate/model_validate_json are class methods, not top-level imports.",
        )
    if task.package == "langchain":
        return (
            "For LangChain 0.2 package-split snippets, import primitives from langchain_core and keep execution local with RunnableLambda or other local runnables.",
            "Prefer assertions on constructed objects and invoke results; avoid referencing module namespaces that were not imported.",
        )
    if task.package == "fastapi":
        return (
            "For FastAPI snippets, build a tiny app plus TestClient request and make assertions match the route's actual JSON response.",
            "Declare constrained request parameters directly with Annotated[..., Query/Path/Form/Cookie(...)]; cookie parameters should not be modeled as request bodies.",
        )
    if task.package == "pandas":
        return (
            "For pandas timezone edge cases, choose timestamps that actually exercise the requested DST condition and assert on the transformed Timestamp or Series.",
            "Use deterministic local DataFrame/Series examples; avoid assumptions that depend on the host timezone.",
        )
    if task.package == "sqlalchemy":
        return (
            "For SQLAlchemy 2 snippets, use in-memory SQLite such as create_engine('sqlite:///:memory:') or URL.create('sqlite', database=':memory:'); avoid external drivers or placeholder URLs.",
            "Import typed ORM APIs from sqlalchemy.orm, including DeclarativeBase, Mapped, mapped_column, and Session when needed.",
            "For Core/result demos, create local tables or use text('select 42 as value'), then assert with scalar_one(), mappings().one(), or row._mapping as appropriate.",
            "When building Table metadata, pass Column('name', Integer, ...) objects; mapped attributes should use Mapped[T] with mapped_column(...).",
        )
    if task.package == "scikit-learn":
        return (
            "For scikit-learn snippets, instantiate a real estimator or transformer, fit it on tiny local arrays/DataFrames, then assert on the concrete transformed output.",
            "If using set_output(transform='pandas'), keep the returned estimator and call fit_transform on it.",
            "With OneHotEncoder(sparse_output=False), the transformed result is already a NumPy ndarray; do not call toarray().",
            "For make_scorer response selection, use response_method='predict_proba' or another supported string rather than removed boolean flags.",
        )
    return ()


def _task_repair_hints() -> dict[str, tuple[str, ...]]:
    return {
        "pydantic-v2-validate-json": (
            "Define a BaseModel subclass and call Model.model_validate_json(json_string) as a class method.",
            "Do not import model_validate_json from pydantic and do not use parse_raw or parse_obj_as.",
        ),
        "pydantic-v2-model-validator": (
            "Define a BaseModel subclass with annotated fields before adding @model_validator.",
            "For mode='after', write an instance method such as def check_order(self): ... return self.",
            "Instantiate the model with valid data so the snippet can pass while still demonstrating the validator.",
        ),
        "pydantic-v2-field-serializer": (
            "Use a concrete serializable type such as datetime.date for the field value.",
            "The @field_serializer method should accept the typed field value and return a string.",
            "Assert model.model_dump() equals the serialized dictionary.",
        ),
        "openai-v1-models": (
            "Instantiate OpenAI with a dummy key, then check hasattr(client.models, 'list') without calling client.models.list().",
            "Do not call any OpenAI network method.",
        ),
        "langchain-new-chain": (
            "Use langchain_core.prompts.ChatPromptTemplate and langchain_core.runnables.RunnableLambda.",
            "Compose prompt | RunnableLambda(...) and invoke it locally; do not import RunnableSequence, LLMChain, OpenAI, or ChatOpenAI.",
        ),
        "fastapi-new-response-model-dump": (
            "Define a small Pydantic BaseModel and a FastAPI route with response_model set to that model.",
            "Inside the route, create a model instance, call model_dump(), and return that dictionary.",
            "Assert the TestClient JSON exactly matches the returned fields.",
        ),
        "fastapi-new-model-json-schema": (
            "Call Model.model_json_schema() inside a local route or helper and check for a stable key such as 'name' in schema['properties'].",
            "Avoid brittle assertions about optional example metadata.",
        ),
        "fastapi-new-cookie-pattern": (
            "Import Annotated from typing and use Cookie(pattern='^[a-z]+$') for the cookie parameter.",
            "Use TestClient with cookies={'session_id': 'abc'} and assert the returned JSON matches that cookie value.",
        ),
    }


def _fenced(text: str, language: str) -> str:
    return f"```{language}\n{text.rstrip()}\n```"
