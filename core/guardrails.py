"""Deterministic guardrails for grounded RAG responses.

These checks reduce unsupported answers; they do not guarantee factual correctness.
"""
from dataclasses import asdict, dataclass
import re
import unicodedata


@dataclass(frozen=True)
class RetrievalAssessment:
    sufficient: bool
    confidence: float
    reason: str
    matched_terms: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        data = asdict(self)
        data["matched_terms"] = list(self.matched_terms)
        return data


@dataclass(frozen=True)
class SourceValidation:
    valid: bool
    cited_refs: tuple[int, ...]
    invalid_refs: tuple[int, ...]
    invalid_pages: tuple[int, ...]
    invalid_sources: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict:
        data = asdict(self)
        data["cited_refs"] = list(self.cited_refs)
        data["invalid_refs"] = list(self.invalid_refs)
        return data


_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did",
    "do", "does", "for", "from", "how", "i", "in", "is", "it", "me", "of",
    "on", "or", "our", "please", "should", "tell", "that", "the", "their",
    "them", "there", "this", "to", "us", "was", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_CITATION_RE = re.compile(r"\[(\d+)\]")


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text) if t.lower() not in _STOP_WORDS}


def validate_query(question: str) -> tuple[bool, str | None]:
    """Reject malformed requests before retrieval; do not classify user intent as malicious."""
    if not isinstance(question, str) or not question.strip():
        return False, "The question is empty. Please enter a question."
    if len(question) > 4000:
        return False, "The question is too long. Please keep it under 4,000 characters."
    if not any(ch.isalnum() for ch in question):
        return False, "The question must contain readable text."
    if any(unicodedata.category(ch) == "Cc" and ch not in "\n\r\t" for ch in question):
        return False, "The question contains unsupported control characters."
    return True, None


def assess_retrieval_confidence(results, question: str = "", min_overlap: float = 0.20) -> RetrievalAssessment:
    """Estimate evidence relevance using query-term coverage, not incomparable vector/RRF scores."""
    if not results:
        return RetrievalAssessment(False, 0.0, "No document chunks were retrieved.")
    query_terms = _tokens(question)
    if not query_terms:
        return RetrievalAssessment(False, 0.0, "The question has no searchable content terms.")

    retrieved_terms: set[str] = set()
    for item in results[:5]:
        chunk = getattr(item, "chunk", item)
        retrieved_terms.update(_tokens(getattr(chunk, "text", "")))
    matched_terms = query_terms.intersection(retrieved_terms)
    coverage = len(matched_terms) / len(query_terms)

    # Aggregate the top chunks so evidence split across adjacent chunks is not
    # rejected merely because no single chunk contains every query term.
    sufficient = bool(matched_terms) and coverage >= min_overlap
    if sufficient:
        return RetrievalAssessment(True, round(coverage, 4), "Retrieved evidence overlaps the question.", tuple(sorted(matched_terms)))
    return RetrievalAssessment(False, round(coverage, 4), "Retrieved chunks do not contain enough query-specific evidence.", tuple(sorted(matched_terms)))


def build_refusal(reason: str) -> str:
    """Return a concise, user-facing unknown/refusal response."""
    normalized = (reason or "").strip().lower()
    if "empty" in normalized or "readable" in normalized or "long" in normalized or "control" in normalized:
        return reason.strip()
    if "no document chunks" in normalized:
        return "I couldn't find information in the provided documents that answers this question."
    return "I couldn't find enough supporting information in the available documents to answer this question."


def validate_answer_sources(answer: str, retrieved_chunks) -> SourceValidation:
    """Ensure every numeric source citation points to a chunk supplied to the model."""
    citations = [int(value) for value in _CITATION_RE.findall(answer or "")]
    if not citations:
        return SourceValidation(False, (), (), (), (), "The answer did not include a source citation.")
    allowed = set(range(1, len(retrieved_chunks) + 1))
    invalid = tuple(sorted(set(c for c in citations if c not in allowed)))
    cited = tuple(sorted(set(citations)))
    if invalid:
        return SourceValidation(False, cited, invalid, (), (), "The answer cited source references that were not retrieved.")

    cited_chunks = [retrieved_chunks[ref - 1] for ref in cited]
    available_sources = set()
    available_pages = set()
    for item in cited_chunks:
        chunk = getattr(item, "chunk", item)
        source = getattr(chunk, "source", "")
        if source:
            available_sources.add(str(source).replace("\\", "/").rsplit("/", 1)[-1].lower())
        metadata = getattr(chunk, "metadata", {}) or {}
        start, end = metadata.get("page_number"), metadata.get("page_end")
        if isinstance(start, int):
            available_pages.update(range(start, (end if isinstance(end, int) else start) + 1))

    page_mentions = [int(value) for value in re.findall(r"\bpages?\s+(\d+)\b", answer or "", re.IGNORECASE)]
    invalid_pages = tuple(sorted(set(page for page in page_mentions if page not in available_pages)))
    source_mentions = [value.lower() for value in re.findall(r"\b[\w.-]+\.(?:pdf|docx|txt|md|markdown)\b", answer or "", re.IGNORECASE)]
    invalid_sources = tuple(sorted(set(name for name in source_mentions if name not in available_sources)))
    if invalid_pages or invalid_sources:
        return SourceValidation(False, cited, (), invalid_pages, invalid_sources,
                                "The answer mentioned page numbers or document names not present in its cited sources.")
    return SourceValidation(True, cited, (), (), (), "All cited references and explicit source details belong to retrieved results.")
