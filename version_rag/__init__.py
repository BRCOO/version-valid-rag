"""Version-aware retrieval prototype for software API documentation."""

from .models import EvidenceChunk, RetrievalResult, Task
from .retriever import LexicalRetriever
from .versioning import VersionConstraint

__all__ = [
    "EvidenceChunk",
    "LexicalRetriever",
    "RetrievalResult",
    "Task",
    "VersionConstraint",
]

