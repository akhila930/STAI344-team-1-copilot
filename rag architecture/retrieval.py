"""Embed the question and return the most relevant chunks with source identifiers."""
from dataclasses import dataclass
from typing import Callable

from rag.chunking import Chunk
from rag.index import VectorIndex


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, index: VectorIndex, embed_fn: Callable[[list[str]], list[list[float]]],
                 top_k: int = 4, min_score: float = 0.25):
        self.index, self.embed_fn, self.top_k, self.min_score = index, embed_fn, top_k, min_score

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        if not question.strip() or len(self.index) == 0:
            return []
        qvec = self.embed_fn([question])[0]
        return [RetrievedChunk(c, s) for c, s in self.index.search(qvec, self.top_k, self.min_score)]
