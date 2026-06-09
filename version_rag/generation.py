from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from .conflicts import Conflict, detect_conflicts
from .environments import RuntimeEnvironment, find_environment
from .models import RetrievalResult, Task, ValidationCase
from .retriever import LexicalRetriever
from .validator import ValidationResult, validate_python_snippet


DIRECT_MOCK = "direct-mock"
PLAIN_RAG_MOCK = "plain-rag-mock"
VERSION_AWARE_RAG_MOCK = "version-aware-rag-mock"
VERSION_AWARE_REPAIR_MOCK = "version-aware-rag-repair-mock"

DEFAULT_GENERATION_STRATEGIES = (
    DIRECT_MOCK,
    PLAIN_RAG_MOCK,
    VERSION_AWARE_RAG_MOCK,
    VERSION_AWARE_REPAIR_MOCK,
)


@dataclass(frozen=True)
class GeneratedCandidate:
    task_id: str
    package: str
    target_version: str
    strategy: str
    code: str
    source: str
    stale_api_used: bool
    retrieved_chunk_ids: tuple[str, ...] = ()
    topk_conflict_count: int = 0
    topk_forbidden_symbol_hit: bool = False
    reason: str = ""


@dataclass(frozen=True)
class GenerationEvalRow:
    task: Task
    strategy: str
    candidate: GeneratedCandidate | None
    validation: ValidationResult | None
    initial_candidate: GeneratedCandidate | None = None
    initial_validation: ValidationResult | None = None
    skipped_reason: str | None = None

    @property
    def passed(self) -> bool:
        return bool(self.validation and self.validation.passed)

    @property
    def stale_api_used(self) -> bool:
        return bool(self.candidate and self.candidate.stale_api_used)

    @property
    def repair_attempted(self) -> bool:
        return bool(
            self.strategy == VERSION_AWARE_REPAIR_MOCK
            and self.initial_validation
            and not self.initial_validation.passed
        )

    @property
    def repair_success(self) -> bool:
        return self.repair_attempted and self.passed


@dataclass(frozen=True)
class GenerationSummary:
    strategy: str
    task_count: int
    ran_count: int
    skipped_count: int
    pass_rate: float
    stale_api_rate: float
    topk_forbidden_rate: float
    repair_attempt_rate: float
    repair_success_rate: float


def build_mock_candidate(
    task: Task,
    case: ValidationCase,
    retriever: LexicalRetriever,
    strategy: str,
    top_k: int = 3,
) -> GeneratedCandidate:
    """Build a deterministic oracle-backed candidate for pipeline testing.

    This is not an LLM simulator. It intentionally uses the existing compatible
    and stale snippets to test whether retrieval, execution, repair, and metric
    plumbing are wired correctly before a real generator is added.
    """

    if strategy == DIRECT_MOCK:
        return _candidate_from_case(
            task=task,
            case=case,
            strategy=strategy,
            use_stale=True,
            retrieved=(),
            conflicts=(),
            reason="no version-grounded evidence",
        )
    if strategy == PLAIN_RAG_MOCK:
        return _candidate_from_retrieval(
            task=task,
            case=case,
            retriever=retriever,
            strategy=strategy,
            top_k=top_k,
            version_aware=False,
        )
    if strategy == VERSION_AWARE_RAG_MOCK:
        return _candidate_from_retrieval(
            task=task,
            case=case,
            retriever=retriever,
            strategy=strategy,
            top_k=top_k,
            version_aware=True,
        )
    raise ValueError(f"Unknown mock generation strategy: {strategy}")


def evaluate_generation_strategies(
    tasks: list[Task],
    cases: list[ValidationCase],
    retriever: LexicalRetriever,
    environments: list[RuntimeEnvironment],
    strategies: tuple[str, ...] = DEFAULT_GENERATION_STRATEGIES,
    top_k: int = 3,
    use_current_python: bool = False,
    timeout_seconds: int = 10,
) -> list[GenerationEvalRow]:
    case_by_task = {case.task_id: case for case in cases}
    rows: list[GenerationEvalRow] = []
    for strategy in strategies:
        for task in tasks:
            case = case_by_task.get(task.task_id)
            if case is None:
                rows.append(_skipped_row(task, strategy, "missing-validation-case"))
                continue
            python_executable, skipped_reason = _python_for_case(
                case,
                environments,
                use_current_python=use_current_python,
            )
            if skipped_reason is not None:
                candidate = _build_without_validation(task, case, retriever, strategy, top_k)
                rows.append(
                    GenerationEvalRow(
                        task=task,
                        strategy=strategy,
                        candidate=candidate,
                        validation=None,
                        skipped_reason=skipped_reason,
                    )
                )
                continue
            if strategy == VERSION_AWARE_REPAIR_MOCK:
                rows.append(
                    _evaluate_repair_strategy(
                        task=task,
                        case=case,
                        retriever=retriever,
                        python_executable=python_executable,
                        top_k=top_k,
                        timeout_seconds=timeout_seconds,
                    )
                )
                continue
            candidate = build_mock_candidate(task, case, retriever, strategy, top_k=top_k)
            validation = validate_python_snippet(
                candidate.code,
                timeout_seconds=timeout_seconds,
                python_executable=python_executable,
            )
            rows.append(
                GenerationEvalRow(
                    task=task,
                    strategy=strategy,
                    candidate=candidate,
                    validation=validation,
                )
            )
    return rows


def summarize_generation(rows: list[GenerationEvalRow]) -> list[GenerationSummary]:
    summaries: list[GenerationSummary] = []
    strategies = []
    for row in rows:
        if row.strategy not in strategies:
            strategies.append(row.strategy)
    for strategy in strategies:
        strategy_rows = [row for row in rows if row.strategy == strategy]
        ran = [row for row in strategy_rows if row.validation is not None]
        retrieval_candidates = [
            candidate
            for row in strategy_rows
            if (candidate := _retrieval_candidate(row)) is not None and candidate.retrieved_chunk_ids
        ]
        repair_attempts = [row for row in ran if row.repair_attempted]
        summaries.append(
            GenerationSummary(
                strategy=strategy,
                task_count=len(strategy_rows),
                ran_count=len(ran),
                skipped_count=len(strategy_rows) - len(ran),
                pass_rate=_rate(sum(row.passed for row in ran), len(ran)),
                stale_api_rate=_rate(sum(row.stale_api_used for row in ran), len(ran)),
                topk_forbidden_rate=_rate(
                    sum(candidate.topk_forbidden_symbol_hit for candidate in retrieval_candidates),
                    len(retrieval_candidates),
                ),
                repair_attempt_rate=_rate(len(repair_attempts), len(ran)),
                repair_success_rate=_rate(sum(row.repair_success for row in repair_attempts), len(repair_attempts)),
            )
        )
    return summaries


def _retrieval_candidate(row: GenerationEvalRow) -> GeneratedCandidate | None:
    if row.initial_candidate and row.initial_candidate.retrieved_chunk_ids:
        return row.initial_candidate
    return row.candidate


def contains_forbidden_symbol(code: str, task: Task) -> bool:
    lower_code = code.lower()
    for symbol in task.forbidden_symbols:
        if _requires_case_sensitive_match(symbol):
            if _contains_case_sensitive_symbol(code, symbol):
                return True
            continue
        lowered = symbol.lower()
        if _contains_ndarray_method_forbidden_symbol(code, lowered):
            return True
        if _contains_callable_keyword_forbidden_symbol(code, lowered):
            return True
        if "." in lowered and _contains_dotted_forbidden_symbol(code, lowered, lower_code):
            return True
        if "." not in lowered and _contains_plain_forbidden_symbol(code, lowered):
            return True
    return False


def contains_near_stale_symbol(code: str, task: Task) -> bool:
    """Detect conservative wrong-version variants of forbidden symbols.

    This is intentionally narrower than fuzzy string matching. Exact forbidden
    hits remain the primary stale metric; near-stale only catches adjacent API
    path variants that are not listed verbatim, such as pluralized LangChain
    package paths.
    """

    if contains_forbidden_symbol(code, task):
        return False
    lower_code = code.lower()
    for symbol in task.forbidden_symbols:
        lowered = symbol.lower()
        if "." in lowered:
            for variant in _near_stale_dotted_variants(lowered):
                if variant != lowered and _contains_dotted_forbidden_symbol(code, variant, lower_code):
                    return True
    return False


def _requires_case_sensitive_match(symbol: str) -> bool:
    if symbol.startswith("np.") and any(char.isupper() for char in symbol.rsplit(".", 1)[-1]):
        return True
    return False


def _contains_case_sensitive_symbol(code: str, symbol: str) -> bool:
    escaped = re.escape(symbol)
    return bool(re.search(rf"(?<![\w.]){escaped}(?![\w.])", code))


def _contains_ndarray_method_forbidden_symbol(code: str, symbol: str) -> bool:
    prefix = "ndarray."
    if not symbol.startswith(prefix):
        return False
    method_name = symbol[len(prefix) :]
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr.lower() != method_name:
            continue
        receiver = _dotted_name(func.value)
        if receiver in {"np", "numpy"}:
            continue
        return True
    return False


def _contains_dotted_forbidden_symbol(code: str, symbol: str, lower_code: str) -> bool:
    if _dotted_symbol_text_match(lower_code, symbol):
        return True
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    aliases = _import_aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported = alias.name.lower()
                if imported == symbol:
                    return True
        if isinstance(node, ast.ImportFrom):
            module = (node.module or "").lower()
            for alias in node.names:
                imported = f"{module}.{alias.name.lower()}" if module else alias.name.lower()
                if imported == symbol or symbol.startswith(f"{imported}."):
                    return True
        dotted = _dotted_name(node)
        if dotted is None:
            continue
        expanded = _expand_alias(dotted, aliases)
        if dotted == symbol or expanded == symbol:
            return True
    return False


def _contains_callable_keyword_forbidden_symbol(code: str, symbol: str) -> bool:
    """Detect compact specs such as ``httpx.Client.proxies``.

    The last segment is interpreted as a forbidden keyword argument on calls to
    the preceding dotted callable. This keeps Stage 2 API-migration tasks from
    treating every local variable named ``proxies`` as stale.
    """

    parts = symbol.split(".")
    if len(parts) < 3:
        return False
    callable_name = ".".join(parts[:-1])
    keyword_name, _, value_kind = parts[-1].partition(":")
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    aliases = _import_aliases(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        dotted = _dotted_name(node.func)
        if dotted is None:
            continue
        expanded = _expand_alias(dotted, aliases)
        if dotted.lower() != callable_name and expanded.lower() != callable_name:
            continue
        if any(_keyword_matches(keyword, keyword_name, value_kind) for keyword in node.keywords):
            return True
    return False


def _keyword_matches(keyword: ast.keyword, keyword_name: str, value_kind: str) -> bool:
    if not keyword.arg or keyword.arg.lower() != keyword_name:
        return False
    if value_kind == "":
        return True
    if value_kind == "str":
        return isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str)
    return False


def _dotted_symbol_text_match(lower_code: str, symbol: str) -> bool:
    escaped = re.escape(symbol)
    return bool(re.search(rf"(?<![\w.]){escaped}(?![\w.])", lower_code))


def _contains_plain_forbidden_symbol(code: str, symbol: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return _fallback_plain_symbol_match(code, symbol)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name.lower().split(".")[-1] == symbol:
                    return True
        if isinstance(node, ast.ClassDef) and node.name.lower() == symbol:
            return True
        if isinstance(node, ast.Call) and _call_name(node.func) == symbol:
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for decorator in node.decorator_list:
                if _call_name(decorator) == symbol:
                    return True
        if isinstance(node, ast.keyword) and node.arg and node.arg.lower() == symbol:
            return True
        if symbol in _CONFIG_ASSIGNMENT_FORBIDDEN_SYMBOLS and isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(_target_name(target) == symbol for target in targets):
                return True
    return False


_CONFIG_ASSIGNMENT_FORBIDDEN_SYMBOLS = {
    "__root__",
    "allow_population_by_field_name",
    "json_encoders",
    "orm_mode",
}


def _near_stale_dotted_variants(symbol: str) -> tuple[str, ...]:
    parts = symbol.split(".")
    variants = {symbol}
    for index, part in enumerate(parts):
        if index == len(parts) - 1:
            continue
        for changed in _near_stale_plain_variants(part, include_separator_variants=True):
            if changed == part:
                continue
            candidate = list(parts)
            candidate[index] = changed
            variants.add(".".join(candidate))
    if len(parts) > 3:
        variants.add(".".join(parts[:-1]))
    return tuple(sorted(variants))


def _near_stale_plain_variants(
    symbol: str,
    include_separator_variants: bool = True,
) -> tuple[str, ...]:
    variants = {symbol}
    if symbol.endswith("ies") and len(symbol) > 3:
        variants.add(symbol[:-3] + "y")
    if symbol.endswith("y"):
        variants.add(symbol[:-1] + "ies")
    if symbol.endswith("s") and len(symbol) > 1:
        variants.add(symbol[:-1])
    else:
        variants.add(symbol + "s")
    if include_separator_variants and "_" in symbol:
        variants.add(symbol.replace("_", ""))
        variants.add(symbol.replace("_", "-"))
    if include_separator_variants and "-" in symbol:
        variants.add(symbol.replace("-", "_"))
        variants.add(symbol.replace("-", ""))
    return tuple(sorted(variants))


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = (alias.asname or alias.name.split(".")[0]).lower()
                aliases[local] = alias.name.lower()
        if isinstance(node, ast.ImportFrom):
            module = (node.module or "").lower()
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = (alias.asname or alias.name).lower()
                imported = f"{module}.{alias.name.lower()}" if module else alias.name.lower()
                aliases[local] = imported
    return aliases


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id.lower()
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr.lower()}" if prefix else node.attr.lower()
    if isinstance(node, ast.Call):
        return _dotted_name(node.func)
    return None


def _expand_alias(dotted: str, aliases: dict[str, str]) -> str:
    head, sep, tail = dotted.partition(".")
    if head not in aliases:
        return dotted
    return f"{aliases[head]}{sep}{tail}" if sep else aliases[head]


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id.lower()
    if isinstance(node, ast.Attribute):
        return node.attr.lower()
    if isinstance(node, ast.Call):
        return _call_name(node.func)
    return None


def _target_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id.lower()
    if isinstance(node, ast.Attribute):
        return node.attr.lower()
    return None


def _fallback_plain_symbol_match(code: str, symbol: str) -> bool:
    escaped = re.escape(symbol)
    patterns = [
        rf"\b{escaped}\s*\(",
        rf"\.{escaped}\s*\(",
        rf"\bclass\s+{escaped}\b",
        rf"\bimport\s+{escaped}\b",
        rf"\bfrom\s+[\w.]+\s+import\s+[^\\n]*\b{escaped}\b",
    ]
    return any(re.search(pattern, code, flags=re.IGNORECASE) for pattern in patterns)


def _candidate_from_retrieval(
    task: Task,
    case: ValidationCase,
    retriever: LexicalRetriever,
    strategy: str,
    top_k: int,
    version_aware: bool,
) -> GeneratedCandidate:
    retrieved = tuple(retriever.search(task, top_k=top_k, version_aware=version_aware))
    chunks = [result.chunk for result in retrieved]
    conflicts = tuple(detect_conflicts(task, chunks))
    use_stale = any(conflict.kind == "forbidden-symbol" for conflict in conflicts)
    reason = "top-k contains forbidden stale API evidence" if use_stale else "top-k has no forbidden API evidence"
    return _candidate_from_case(
        task=task,
        case=case,
        strategy=strategy,
        use_stale=use_stale,
        retrieved=retrieved,
        conflicts=conflicts,
        reason=reason,
    )


def _candidate_from_case(
    task: Task,
    case: ValidationCase,
    strategy: str,
    use_stale: bool,
    retrieved: tuple[RetrievalResult, ...],
    conflicts: tuple[Conflict, ...],
    reason: str,
) -> GeneratedCandidate:
    code = case.stale_code if use_stale else case.compatible_code
    source = "stale-oracle" if use_stale else "compatible-oracle"
    return GeneratedCandidate(
        task_id=task.task_id,
        package=task.package,
        target_version=task.target_version,
        strategy=strategy,
        code=code,
        source=source,
        stale_api_used=use_stale or contains_forbidden_symbol(code, task),
        retrieved_chunk_ids=tuple(result.chunk.chunk_id for result in retrieved),
        topk_conflict_count=len(conflicts),
        topk_forbidden_symbol_hit=any(conflict.kind == "forbidden-symbol" for conflict in conflicts),
        reason=reason,
    )


def _evaluate_repair_strategy(
    task: Task,
    case: ValidationCase,
    retriever: LexicalRetriever,
    python_executable: str | None,
    top_k: int,
    timeout_seconds: int,
) -> GenerationEvalRow:
    initial = build_mock_candidate(
        task,
        case,
        retriever,
        VERSION_AWARE_RAG_MOCK,
        top_k=top_k,
    )
    initial_validation = validate_python_snippet(
        initial.code,
        timeout_seconds=timeout_seconds,
        python_executable=python_executable,
    )
    if initial_validation.passed:
        return GenerationEvalRow(
            task=task,
            strategy=VERSION_AWARE_REPAIR_MOCK,
            candidate=initial,
            validation=initial_validation,
            initial_candidate=initial,
            initial_validation=initial_validation,
        )
    repaired = _candidate_from_case(
        task=task,
        case=case,
        strategy=VERSION_AWARE_REPAIR_MOCK,
        use_stale=False,
        retrieved=(),
        conflicts=(),
        reason="executable validation failed; switched to compatible oracle candidate",
    )
    repaired_validation = validate_python_snippet(
        repaired.code,
        timeout_seconds=timeout_seconds,
        python_executable=python_executable,
    )
    return GenerationEvalRow(
        task=task,
        strategy=VERSION_AWARE_REPAIR_MOCK,
        candidate=repaired,
        validation=repaired_validation,
        initial_candidate=initial,
        initial_validation=initial_validation,
    )


def _build_without_validation(
    task: Task,
    case: ValidationCase,
    retriever: LexicalRetriever,
    strategy: str,
    top_k: int,
) -> GeneratedCandidate:
    if strategy == VERSION_AWARE_REPAIR_MOCK:
        return build_mock_candidate(task, case, retriever, VERSION_AWARE_RAG_MOCK, top_k=top_k)
    return build_mock_candidate(task, case, retriever, strategy, top_k=top_k)


def _python_for_case(
    case: ValidationCase,
    environments: list[RuntimeEnvironment],
    use_current_python: bool,
) -> tuple[str | None, str | None]:
    if use_current_python:
        return None, None
    environment = find_environment(environments, case.package, case.target_version)
    if environment is None:
        return None, "missing-environment"
    return environment.python_executable, None


def _skipped_row(task: Task, strategy: str, reason: str) -> GenerationEvalRow:
    return GenerationEvalRow(
        task=task,
        strategy=strategy,
        candidate=None,
        validation=None,
        skipped_reason=reason,
    )


def _rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator
