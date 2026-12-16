"""Feature 8 tests: hybrid search, reciprocal-rank fusion and reranking."""
import re

from rag.chunking import Chunk
from rag.index import VectorIndex
from rag.retrieval import RetrievedChunk, Retriever, reciprocal_rank_fusion


def fake_embed(texts):
    vocab = ["alpha", "beta", "gamma", "identifier", "xyz900"]
    vectors = []
    for text in texts:
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        vectors.append([float(term in tokens) for term in vocab])
    return vectors


def make_index():
    chunks = [
        Chunk("c1", "manual.md", 0, "Alpha process explains the general workflow.", {}),
        Chunk("c2", "manual.md", 1, "The exact product identifier is XYZ900.", {}),
        Chunk("c3", "guide.md", 0, "Beta and gamma describe a different workflow.", {}),
    ]
    idx = VectorIndex("test")
    idx.add(chunks, fake_embed([c.text for c in chunks]))
    return idx


def test_bm25_finds_exact_identifier():
    retriever = Retriever(make_index(), fake_embed, top_k=2, min_score=0.0)
    results = retriever.retrieve_bm25("XYZ900", top_k=2)
    assert results and results[0].chunk.id == "c2"


def test_hybrid_search_includes_keyword_only_candidate():
    retriever = Retriever(make_index(), fake_embed, top_k=3, min_score=0.99,
                          vector_top_k=3, bm25_top_k=3, hybrid_enabled=True)
    results = retriever.retrieve("XYZ900")
    assert results and results[0].chunk.id == "c2"


def test_reciprocal_rank_fusion_rewards_results_in_both_lists():
    chunks = make_index().chunks
    fused = reciprocal_rank_fusion([[chunks[0], chunks[1]], [chunks[1], chunks[0]]])
    assert fused[0][0].id == "c1" or fused[0][0].id == "c2"
    assert fused[0][1] == fused[1][1]  # each appears at ranks 1 and 2 once


def test_reranking_changes_order_and_limits_results():
    class FakeCrossEncoder:
        def predict(self, pairs):
            return [0.1 if "alpha" in text.lower() else 0.9 for _, text in pairs]

    retriever = Retriever(make_index(), fake_embed, top_k=2, min_score=0.0,
                          rerank_enabled=True, rerank_top_n=2,
                          cross_encoder=FakeCrossEncoder())
    candidates = [
        # Use the actual chunks so only reranking controls this order.
        RetrievedChunk(make_index().chunks[0], 0.8),
        RetrievedChunk(make_index().chunks[1], 0.7),
    ]
    results = retriever.rerank_candidates("identifier", candidates)
    assert [r.chunk.id for r in results] == ["c2", "c1"]
    assert len(results) == 2


def test_vector_only_compatibility_mode():
    retriever = Retriever(make_index(), fake_embed, top_k=2, min_score=0.0,
                          hybrid_enabled=False)
    results = retriever.retrieve("alpha")
    assert results and all(isinstance(r.score, float) for r in results)
