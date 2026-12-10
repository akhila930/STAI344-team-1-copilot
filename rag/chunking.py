


"""Split text into overlapping, configurable chunks. Pure functions; no model needed."""
import bisect
import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    id: str        # "<source>#<index>"
    source: str    # file name / identifier, preserved for citations
    index: int
    text: str
    metadata: dict = field(default_factory=dict)


def chunk_spans(text: str, size: int = 800, overlap: int = 100) -> list[tuple[int, str]]:
    """Like chunk_text, but returns (start_offset_in_stripped_text, piece) so callers can map
    each chunk back to its position in the document (used for page/section metadata)."""
    if size <= 0:
        raise ValueError("size must be > 0")
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    text = text.strip()
    if not text:
        return []

    spans, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:  # prefer a natural boundary in the back half of the window
            floor = start + size // 2
            for sep in ("\n\n", "\n", ". ", " "):
                cut = text.rfind(sep, floor, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        raw = text[start:end]
        piece = raw.strip()
        if piece:
            spans.append((start + len(raw) - len(raw.lstrip()), piece))
        if end >= n:
            break
        start = max(end - overlap, start + 1)  # always make progress
    return spans


def chunk_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    return [piece for _, piece in chunk_spans(text, size, overlap)]


# PDF extraction (core/file_ingestion.py) writes "[Page N]" before each page's text.
PAGE_MARKER = re.compile(r"\[Page (\d+)\]\n?")
MARKDOWN_HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)


def strip_page_markers(text: str) -> str:
    """Remove the extraction-time "[Page N]" markers so they are not shown as document text."""
    return PAGE_MARKER.sub("", text).strip()


def _page_at(markers: list[tuple[int, int]], offset: int):
    """Page number in effect at a text offset, or None if no marker precedes it."""
    i = bisect.bisect_right([m[0] for m in markers], offset) - 1
    return markers[i][1] if i >= 0 else None


def chunk_document(source: str, text: str, size: int, overlap: int,
                   metadata: dict | None = None) -> list[Chunk]:
    """Chunk one document. Each chunk gets its own metadata copy with, when truly known:
    page_number / page_end (PDF only, from real page markers) and section (Markdown headings).
    Anything not known stays None; nothing is guessed."""
    metadata = dict(metadata or {})
    text = text.strip()
    is_pdf = metadata.get("extension") == ".pdf"
    page_markers = [(m.start(), int(m.group(1))) for m in PAGE_MARKER.finditer(text)] if is_pdf else []
    headings = (
        [(m.start(), m.group(1).strip()) for m in MARKDOWN_HEADING.finditer(text)]
        if metadata.get("extension") in (".md", ".markdown") else []
    )

    chunks = []
    for i, (start, piece) in enumerate(chunk_spans(text, size, overlap)):
        meta = dict(metadata)
        if page_markers:
            end = start + len(piece)
            # A chunk may begin inside a page and run onto the next one: record the real range.
            meta["page_number"] = _page_at(page_markers, start)
            meta["page_end"] = _page_at(page_markers, max(start, end - 1))
        h = bisect.bisect_right([x[0] for x in headings], start) - 1
        meta["section"] = headings[h][1] if h >= 0 else None
        chunks.append(Chunk(f"{source}#{i}", source, i, piece, meta))
    return chunks