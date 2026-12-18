"""Central configuration. Every value can be overridden by an environment variable (see .env.example)."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # repo root, so paths work from any CWD



def _env(name: str, default, cast=str):
    raw = os.getenv(name)
    return default if raw in (None, "") else cast(raw)


@dataclass(frozen=True)
class Settings:
    # --- Ollama ---
    ollama_base_url: str = "http://localhost:11434"
    model: str = "llama3"
    embed_model: str = "nomic-embed-text"
    timeout_s: float = 120.0
    # --- local rate limit (generation only) ---
    rate_limit_calls: int = 5
    rate_limit_window_s: float = 60.0
    # --- RAG ---
    chunk_size: int = 800        # characters
    chunk_overlap: int = 100     # characters
    top_k: int = 4
    min_score: float = 0.25
    # Hybrid retrieval (Feature 8)
    vector_top_k: int = 12
    bm25_top_k: int = 12
    hybrid_enabled: bool = True
    rerank_enabled: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 4
    rrf_k: int = 60
    guardrail_min_overlap: float = 0.20
    rrf_k: int = 60      # cosine similarity floor; below this = "not supported by context"
    embed_batch_size: int = 16
    # --- paths ---
    docs_dir: Path = ROOT / "data" / "samples"
    index_path: Path = ROOT / "data" / "index" / "index.json"
    prompt_path: Path = ROOT / "prompts" / "v1_knowledge_assistant.yaml"
    feedback_db_path: Path = ROOT / "data" / "feedback" / "feedback.db"
    manifest_path: Path = ROOT / "data" / "index" / "documents.json"  # document inventory (SCRUM-63)

    @classmethod
    def from_env(cls) -> "Settings":
        d = cls()
        return cls(
            ollama_base_url=_env("OLLAMA_BASE_URL", d.ollama_base_url).rstrip("/"),
            model=_env("OLLAMA_MODEL", d.model),
            embed_model=_env("OLLAMA_EMBED_MODEL", d.embed_model),
            timeout_s=_env("OLLAMA_TIMEOUT_S", d.timeout_s, float),
            rate_limit_calls=_env("RATE_LIMIT_CALLS", d.rate_limit_calls, int),
            rate_limit_window_s=_env("RATE_LIMIT_WINDOW_S", d.rate_limit_window_s, float),
            chunk_size=_env("CHUNK_SIZE", d.chunk_size, int),
            chunk_overlap=_env("CHUNK_OVERLAP", d.chunk_overlap, int),
            top_k=_env("TOP_K", d.top_k, int),
            min_score=_env("MIN_SCORE", d.min_score, float),
            vector_top_k=_env("VECTOR_TOP_K", d.vector_top_k, int),
            bm25_top_k=_env("BM25_TOP_K", d.bm25_top_k, int),
            hybrid_enabled=_env("HYBRID_ENABLED", d.hybrid_enabled, lambda v: v.lower() in ("1", "true", "yes", "on")),
            rerank_enabled=_env("RERANK_ENABLED", d.rerank_enabled, lambda v: v.lower() in ("1", "true", "yes", "on")),
            rerank_model=_env("RERANK_MODEL", d.rerank_model),
            rerank_top_n=_env("RERANK_TOP_N", d.rerank_top_n, int),
            rrf_k=_env("RRF_K", d.rrf_k, int),
            guardrail_min_overlap=_env("GUARDRAIL_MIN_OVERLAP", d.guardrail_min_overlap, float),
            embed_batch_size=_env("EMBED_BATCH_SIZE", d.embed_batch_size, int),
            docs_dir=Path(_env("DOCS_DIR", d.docs_dir)),
            index_path=Path(_env("INDEX_PATH", d.index_path)),
            prompt_path=Path(_env("PROMPT_PATH", d.prompt_path)),
            feedback_db_path=Path(_env("FEEDBACK_DB_PATH", d.feedback_db_path)),
            manifest_path=Path(_env("MANIFEST_PATH", d.manifest_path)),
        )