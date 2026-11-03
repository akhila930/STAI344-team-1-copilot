# Ollama Wrapper and RAG Architecture (implementation)

Implements the milestone-1 flow proposed in `backend-architecture.md` using only the existing
dependencies (requests, PyYAML, pytest). No FastAPI, LangChain, or vector DB.

## Flow

```text
 ingest (offline)                      ask (online)
 ----------------                      ------------
 data/samples/*.md|txt                 question
   -> rag/ingestion.py  (load)           -> rag/retrieval.py  (embed query via wrapper)
   -> rag/chunking.py   (split)          -> rag/index.py      (cosine top-k, min_score)
   -> wrapper.embed()   (Ollama)         -> core/assistant.py (no hits? fixed "not found" reply, no model call)
   -> rag/index.py      (save JSON)      -> prompts/v1_knowledge_assistant.yaml + context
                                         -> wrapper.generate() (Ollama) -> Answer + sources + metrics
```

## Modules

| File | Responsibility |
|---|---|
| `core/config.py` | `Settings` from env vars, repo-root-anchored paths (fixes CWD dependence) |
| `core/errors.py` | Typed errors: connection, timeout, response, rate limit, ingestion, index |
| `core/wrapper.py` | `CappedOllamaClient`: `generate()`, `embed()`, rolling rate limit (generation only), timeouts, real token counts when Ollama reports them |
| `core/assistant.py` | `Assistant.ask()` -> `Answer(text, grounded, sources, generation, retrieval_latency_s, prompt_version)`; `build_assistant()` factory |
| `rag/ingestion.py` | Load `.md`/`.txt` with source metadata |
| `rag/chunking.py` | Configurable size/overlap chunking on natural boundaries |
| `rag/index.py` | Pure-Python cosine vector index, JSON persistence, embed-model mismatch check |
| `rag/retrieval.py` | `Retriever.retrieve(question)` |
| `scripts/ingest.py`, `scripts/ask.py` | Build index / CLI smoke test |
| `tests/test_rag.py` | Fast tests, no Ollama required |

## Run it

```bash
ollama pull llama3 && ollama pull nomic-embed-text
python -m scripts.ingest
python -m scripts.ask "How long can I borrow a laptop?"
python -m pytest tests -q
```

## Design decisions

- **Unanswerable questions are handled in code, not only in the prompt.** Below `MIN_SCORE` no chunks are returned and the model is never called.
- **Retrieved text is delimited and labelled untrusted**, and the system prompt tells the model not to follow instructions inside it.
- **Embedding model is stored in the index**; a mismatch fails loudly instead of returning garbage.
- **Vector store is deliberately swappable**: only `rag/index.py` knows how vectors are stored.

## Needs team confirmation

- `nomic-embed-text` as the embedding model, and the defaults for chunk size, `TOP_K` and `MIN_SCORE`. Tune `MIN_SCORE` against real questions; it depends on the embedding model.
- `generate()` now returns a `GenerationResult` dataclass, not whatever the starter wrapper returned. `app/ui.py` needs a small update, and I haven't seen the original file.
- Wrapper rate limit applies to generation only; embeddings are uncapped so ingestion isn't throttled.
