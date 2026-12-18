"""Transparent retrieval and lightweight answer-quality metrics."""
import math
import re
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+", re.I)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "the", "to", "was", "what", "when",
    "where", "which", "who", "why", "with", "you", "your",
}


def tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text or "") if t.lower() not in _STOPWORDS]


def _matches_expected(item, expected_document: str, expected_page=None) -> bool:
    chunk = item.chunk if hasattr(item, "chunk") else item
    expected = Path(expected_document.replace("\\", "/")).name.casefold()
    actual = Path((chunk.source or "").replace("\\", "/")).name.casefold()
    if actual != expected:
        return False
    if expected_page is None:
        return True
    metadata = chunk.metadata or {}
    start = metadata.get("page_number")
    end = metadata.get("page_end") or start
    return start is not None and start <= expected_page <= (end or start)


def retrieval_metrics(results, expected_document: str, expected_page=None, ks=(1, 3, 5), all_chunks=None) -> dict:
    relevant = [
        _matches_expected(result, expected_document, expected_page)
        for result in results
    ]
    total_relevant = (
        sum(_matches_expected(chunk, expected_document, expected_page) for chunk in all_chunks)
        if all_chunks is not None else 1
    )
    total_relevant = max(total_relevant, 1)
    first_rank = next((i for i, found in enumerate(relevant, start=1) if found), None)
    output = {
        "mrr": 1.0 / first_rank if first_rank else 0.0,
        "relevant_rank": first_rank,
    }
    for k in ks:
        retrieved_relevant = sum(relevant[:k])
        found = retrieved_relevant > 0
        output[f"recall@{k}"] = min(retrieved_relevant / total_relevant, 1.0)
        output[f"hit_rate@{k}"] = 1.0 if found else 0.0
        dcg = sum((1.0 / math.log2(rank + 1)) for rank, yes in enumerate(relevant[:k], start=1) if yes)
        ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(total_relevant, k) + 1))
        output[f"ndcg@{k}"] = dcg / ideal_dcg if ideal_dcg else 0.0
    return output


def token_f1(reference: str, candidate: str) -> float | None:
    ref, pred = tokens(reference), tokens(candidate)
    if not ref or not pred:
        return None
    from collections import Counter
    ref_counts, pred_counts = Counter(ref), Counter(pred)
    overlap = sum((ref_counts & pred_counts).values())
    if not overlap:
        return 0.0
    precision = overlap / sum(pred_counts.values())
    recall = overlap / sum(ref_counts.values())
    return 2 * precision * recall / (precision + recall)


def overlap_ratio(reference: str, candidate: str) -> float | None:
    ref, pred = set(tokens(reference)), set(tokens(candidate))
    if not ref or not pred:
        return None
    return len(ref & pred) / len(ref)


def grounding_overlap(answer: str, evidence: str) -> float | None:
    """Heuristic token-support proxy; not a substitute for semantic faithfulness review."""
    answer_tokens, evidence_tokens = set(tokens(answer)), set(tokens(evidence))
    if not answer_tokens or not evidence_tokens:
        return None
    return len(answer_tokens & evidence_tokens) / len(answer_tokens)
