from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

from .models import EvidenceChunk, RetrievalResult, Task
from .versioning import version_compatibility_score


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


@dataclass(frozen=True)
class RetrievalConfig:
    version_weight: float = 4.0
    deprecated_penalty: float = 0.75
    symbol_bonus: float = 0.5


class LexicalRetriever:
    """A tiny BM25-style retriever with optional version-aware reranking."""

    def __init__(self, chunks: Iterable[EvidenceChunk], config: RetrievalConfig | None = None):
        self.chunks = list(chunks)
        self.config = config or RetrievalConfig()
        self.docs = [tokenize(self._chunk_text(chunk)) for chunk in self.chunks]
        self.doc_freqs = self._doc_freqs(self.docs)
        self.avg_len = sum(len(doc) for doc in self.docs) / max(len(self.docs), 1)

    def search(self, task: Task, top_k: int = 5, version_aware: bool = True) -> list[RetrievalResult]:
        query_tokens = tokenize(task.query + " " + " ".join(task.expected_symbols))
        results = []
        for chunk, doc_tokens in zip(self.chunks, self.docs):
            if chunk.package != task.package:
                continue
            lexical = self._bm25(query_tokens, doc_tokens)
            version_score, reason = version_compatibility_score(chunk.version_range, task.target_version)
            symbol_score = self._symbol_score(task, chunk)
            deprecated_penalty = self.config.deprecated_penalty if chunk.deprecated else 0.0
            if version_aware:
                final = lexical + self.config.version_weight * version_score + symbol_score - deprecated_penalty
            else:
                final = lexical + symbol_score * 0.25
            reasons = [reason]
            if chunk.deprecated:
                reasons.append("deprecated")
            if symbol_score > 0:
                reasons.append("expected-symbol-match")
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    lexical_score=lexical,
                    version_score=version_score,
                    final_score=final,
                    reasons=tuple(reasons),
                )
            )
        return sorted(results, key=lambda result: result.final_score, reverse=True)[:top_k]

    @staticmethod
    def _chunk_text(chunk: EvidenceChunk) -> str:
        return " ".join([chunk.text, chunk.package, " ".join(chunk.symbols), chunk.source])

    @staticmethod
    def _doc_freqs(docs: list[list[str]]) -> dict[str, int]:
        freqs: dict[str, int] = defaultdict(int)
        for doc in docs:
            for token in set(doc):
                freqs[token] += 1
        return dict(freqs)

    def _bm25(self, query_tokens: list[str], doc_tokens: list[str]) -> float:
        if not doc_tokens:
            return 0.0
        counts = Counter(doc_tokens)
        score = 0.0
        k1 = 1.2
        b = 0.75
        total_docs = max(len(self.docs), 1)
        doc_len = len(doc_tokens)
        for token in query_tokens:
            tf = counts.get(token, 0)
            if tf == 0:
                continue
            df = self.doc_freqs.get(token, 0)
            idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1 - b + b * doc_len / max(self.avg_len, 1e-9))
            score += idf * (tf * (k1 + 1)) / denom
        return score

    def _symbol_score(self, task: Task, chunk: EvidenceChunk) -> float:
        expected = {symbol.lower() for symbol in task.expected_symbols}
        actual = {symbol.lower() for symbol in chunk.symbols}
        return self.config.symbol_bonus * len(expected.intersection(actual))
