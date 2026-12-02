"""Minimal local vector store: normalized vectors + cosine similarity in pure Python, saved as JSON.

Fine for hundreds/low-thousands of chunks. If benchmarking shows it is too slow, replace this one
module with an adapter around a real vector store; the rest of the pipeline only uses this interface.
"""
import json
import math
from pathlib import Path
from typing import Callable

from core.errors import IndexError_
from rag.chunking import Chunk


def _normalize(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v] if norm else v


class VectorIndex:
    def __init__(self, embed_model: str):
        self.embed_model = embed_model
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.chunks.extend(chunks)
        self.vectors.extend(_normalize(v) for v in vectors)

    def search(self, query_vec: list[float], top_k: int, min_score: float) -> list[tuple[Chunk, float]]:
        q = _normalize(query_vec)
        scored = [(c, sum(a * b for a, b in zip(q, v))) for c, v in zip(self.chunks, self.vectors)]
        scored = [(c, s) for c, s in scored if s >= min_score]
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:top_k]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embed_model": self.embed_model,
            "chunks": [c.__dict__ for c in self.chunks],
            "vectors": self.vectors,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "VectorIndex":
        path = Path(path)
        if not path.is_file():
            raise IndexError_(f"Index not found at {path}. Run `python -m scripts.ingest` first.")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            idx = cls(raw["embed_model"])
            idx.chunks = [Chunk(**c) for c in raw["chunks"]]
            idx.vectors = raw["vectors"]
        except (ValueError, KeyError, TypeError) as e:
            raise IndexError_(f"Index at {path} is corrupt: {e}") from e
        return idx


def build_index(
    chunks: list[Chunk],
    embed_fn: Callable[[list[str]], list[list[float]]],
    embed_model: str,
    batch_size: int = 16,
) -> VectorIndex:
    idx = VectorIndex(embed_model)
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        idx.add(batch, embed_fn([c.text for c in batch]))
    return idx
