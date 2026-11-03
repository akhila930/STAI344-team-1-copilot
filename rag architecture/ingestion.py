"""Load approved source documents (.md / .txt for milestone 1) with source metadata."""
from dataclasses import dataclass
from pathlib import Path

from core.errors import IngestionError
from rag.chunking import Chunk, chunk_document

SUPPORTED_EXTENSIONS = {".md", ".txt"}


@dataclass(frozen=True)
class Document:
    source: str  # path relative to docs dir
    text: str


def load_documents(docs_dir: Path) -> list[Document]:
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        raise IngestionError(f"Documents directory not found: {docs_dir}")
    docs = []
    for path in sorted(docs_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as e:
                raise IngestionError(f"Could not read {path}: {e}") from e
            docs.append(Document(path.relative_to(docs_dir).as_posix(), text))
    if not docs:
        raise IngestionError(f"No {sorted(SUPPORTED_EXTENSIONS)} files found in {docs_dir}")
    return docs


def chunk_documents(docs: list[Document], size: int, overlap: int) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d.source, d.text, size, overlap)]
