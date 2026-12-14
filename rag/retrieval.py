"""Hybrid retrieval: cosine vector search + BM25, RRF fusion and optional cross-encoder reranking.

The BM25 implementation uses rank-bm25 when installed. A small compatible fallback keeps
offline/unit-test environments usable; production installs should install requirements.txt.
"""
from dataclasses import dataclass
import re
from typing import Callable, Iterable

from rag.chunking import Chunk
from rag.index import VectorIndex


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization shared by BM25 query and corpus."""
    return re.findall(r"[a-z0-9]+", text.lower())


class _FallbackBM25:
    """Okapi BM25 fallback with the same get_scores interface as rank_bm25."""
    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        import math
        self.corpus = corpus
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, corpus)) / max(len(corpus), 1)
        self.doc_freq = {}
        self.term_freq = []
        for doc in corpus:
            frequencies = {}
            for term in doc:
                frequencies[term] = frequencies.get(term, 0) + 1
            self.term_freq.append(frequencies)
            for term in frequencies:
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1
        self.n = len(corpus)
        self._math = math

    def get_scores(self, query: list[str]) -> list[float]:
        scores = []
        for doc, frequencies in zip(self.corpus, self.term_freq):
            score = 0.0
            for term in query:
                tf = frequencies.get(term, 0)
                if not tf:
                    continue
                df = self.doc_freq.get(term, 0)
                idf = self._math.log(1 + (self.n - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1 - self.b + self.b * len(doc) / max(self.avgdl, 1))
                score += idf * tf * (self.k1 + 1) / denom
            scores.append(score)
        return scores


def _make_bm25(corpus: list[list[str]]):
    try:
        from rank_bm25 import BM25Okapi
        return BM25Okapi(corpus)
    except ImportError:
        return _FallbackBM25(corpus)


def reciprocal_rank_fusion(result_lists: Iterable[Iterable], k: int = 60) -> list[tuple[Chunk, float]]:
    """Fuse ranked Chunk lists using RRF; duplicate chunks contribute to one score."""
    if k <= 0:
        raise ValueError("RRF k must be > 0")
    fused: dict[str, tuple[Chunk, float]] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            chunk = item.chunk if isinstance(item, RetrievedChunk) else item[0] if isinstance(item, tuple) else item
            if not isinstance(chunk, Chunk):
                raise TypeError("RRF inputs must contain Chunk, RetrievedChunk, or (Chunk, score)")
            previous = fused.get(chunk.id, (chunk, 0.0))[1]
            fused[chunk.id] = (chunk, previous + 1.0 / (k + rank))
    return sorted(fused.values(), key=lambda pair: pair[1], reverse=True)


class Retriever:
    def __init__(
        self,
        index: VectorIndex,
        embed_fn: Callable[[list[str]], list[list[float]]],
        top_k: int = 4,
        min_score: float = 0.25,
        vector_top_k: int | None = None,
        bm25_top_k: int | None = None,
        rerank_enabled: bool = False,
        rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        rerank_top_n: int | None = None,
        hybrid_enabled: bool = True,
        rrf_k: int = 60,
        cross_encoder=None,
    ):
        self.index, self.embed_fn = index, embed_fn
        self.top_k, self.min_score = top_k, min_score
        self.vector_top_k = vector_top_k or max(top_k * 3, top_k)
        self.bm25_top_k = bm25_top_k or max(top_k * 3, top_k)
        self.rerank_enabled, self.rerank_model = rerank_enabled, rerank_model
        self.rerank_top_n = rerank_top_n or top_k
        self.hybrid_enabled, self.rrf_k = hybrid_enabled, rrf_k
        self._cross_encoder = cross_encoder
        self._bm25 = None
        self._bm25_index_signature = None

    def retrieve_vector(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        if not query.strip() or not len(self.index):
            return []
        qvec = self.embed_fn([query])[0]
        results = self.index.search(qvec, top_k or self.vector_top_k, self.min_score)
        return [RetrievedChunk(chunk, score) for chunk, score in results]

    def _get_bm25(self):
        # Rebuild if chunks have been added/replaced since the previous retrieval.
        signature = tuple((c.id, c.text) for c in self.index.chunks)
        if self._bm25 is None or signature != self._bm25_index_signature:
            corpus = [_tokenize(chunk.text) for chunk in self.index.chunks]
            self._bm25 = _make_bm25(corpus) if corpus else None
            self._bm25_index_signature = signature
        return self._bm25

    def retrieve_bm25(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        if not query.strip() or not len(self.index):
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []
        model = self._get_bm25()
        if model is None:
            return []
        scores = model.get_scores(query_tokens)
        ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
        results = []
        for idx, score in ranked:
            if score <= 0:
                continue
            results.append(RetrievedChunk(self.index.chunks[idx], float(score)))
            if len(results) >= (top_k or self.bm25_top_k):
                break
        return results

    def rerank_candidates(self, query: str, candidates: list[RetrievedChunk],
                           top_n: int | None = None) -> list[RetrievedChunk]:
        """Re-score candidates with a CrossEncoder; model is loaded lazily and locally."""
        if not candidates:
            return []
        model = self._cross_encoder
        if model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "Reranking is enabled but sentence-transformers is not installed. "
                    "Install requirements.txt or set RERANK_ENABLED=false."
                ) from exc
            model = CrossEncoder(self.rerank_model)
            self._cross_encoder = model
        pairs = [(query, item.chunk.text) for item in candidates]
        scores = model.predict(pairs)
        rescored = [RetrievedChunk(item.chunk, float(score))
                    for item, score in zip(candidates, scores)]
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored[:(top_n or self.rerank_top_n)]

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        if not question or not question.strip() or not len(self.index):
            return []
        if not self.hybrid_enabled:
            candidates = self.retrieve_vector(question, self.top_k)
        else:
            vector_results = self.retrieve_vector(question, self.vector_top_k)
            keyword_results = self.retrieve_bm25(question, self.bm25_top_k)
            fused = reciprocal_rank_fusion([vector_results, keyword_results], self.rrf_k)
            candidates = [RetrievedChunk(chunk, score) for chunk, score in fused]
        if self.rerank_enabled:
            return self.rerank_candidates(question, candidates, self.rerank_top_n)
        return candidates[:self.top_k]
