


"""Split text into overlapping, configurable chunks. Pure functions; no model needed."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    id: str        # "<source>#<index>"
    source: str    # file name / identifier, preserved for citations
    index: int
    text: str
    metadata: dict = field(default_factory=dict)


def chunk_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    if size <= 0:
        raise ValueError("size must be > 0")
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    text = text.strip()
    if not text:
        return []

    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:  # prefer a natural boundary in the back half of the window
            floor = start + size // 2
            for sep in ("\n\n", "\n", ". ", " "):
                cut = text.rfind(sep, floor, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)  # always make progress
    return chunks


def chunk_document(source: str, text: str, size: int, overlap: int,
                   metadata: dict | None = None) -> list[Chunk]:
    metadata = dict(metadata or {})
    return [
        Chunk(f"{source}#{i}", source, i, piece, metadata)
        for i, piece in enumerate(chunk_text(text, size, overlap))
    ]
