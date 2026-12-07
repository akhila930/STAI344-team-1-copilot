"""Load and normalize supported text-bearing documents for the RAG index."""
from dataclasses import dataclass, field
from pathlib import Path

from core.errors import IngestionError
from core.file_ingestion import SUPPORTED_EXTENSIONS, extract_file_bytes
from rag.chunking import Chunk, chunk_document

# Images are handled by the chat vision path. Indexing them requires a captioning
# model, so do not silently index raw binary image data as text.
RAG_EXTENSIONS = SUPPORTED_EXTENSIONS - {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class Document:
    source: str
    text: str
    metadata: dict = field(default_factory=dict)


def load_documents(docs_dir: Path) -> list[Document]:
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        raise IngestionError(f"Documents directory not found: {docs_dir}")

    docs: list[Document] = []
    failures: list[str] = []
    seen_hashes: set[str] = set()
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in RAG_EXTENSIONS:
            continue
        try:
            extracted = extract_file_bytes(path.name, path.read_bytes())
            if extracted.sha256 in seen_hashes:
                continue
            seen_hashes.add(extracted.sha256)
            if extracted.text:
                docs.append(Document(
                    path.relative_to(docs_dir).as_posix(),
                    extracted.text,
                    {**extracted.metadata, "warnings": extracted.warnings},
                ))
        except Exception as exc:
            failures.append(f"{path.name}: {exc}")

    if not docs:
        details = "\n".join(failures)
        raise IngestionError(
            f"No readable supported documents found in {docs_dir}."
            + (f" Extraction errors:\n{details}" if details else "")
        )
    return docs


def chunk_documents(docs: list[Document], size: int, overlap: int) -> list[Chunk]:
    return [
        chunk
        for document in docs
        for chunk in chunk_document(
            document.source, document.text, size, overlap, metadata=document.metadata
        )
    ]
