"""Build the vector index from documents in DOCS_DIR.  Run from repo root: python -m scripts.ingest"""
from core.config import Settings
from core.errors import AppError
from core.wrapper import CappedOllamaClient
from rag.index import build_index
from rag.ingestion import chunk_documents, load_documents


def main() -> int:
    s = Settings.from_env()
    client = CappedOllamaClient(s)
    try:
        docs = load_documents(s.docs_dir)
        chunks = chunk_documents(docs, s.chunk_size, s.chunk_overlap)
        print(f"Loaded {len(docs)} unique document(s) -> {len(chunks)} chunk(s). Embedding with {s.embed_model}...")
        for document in docs:
            for warning in document.metadata.get("warnings", []):
                print(f"Warning [{document.source}]: {warning}")
        idx = build_index(chunks, client.embed, s.embed_model, s.embed_batch_size)
        idx.save(s.index_path)
    except AppError as e:
        print(f"Error: {e}")
        return 1
    print(f"Saved index to {s.index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
