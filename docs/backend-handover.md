# Backend Handover: Python Service Contract

## Status
Initial RAG backend implementation based on the team's `rag-architecture` branch. The backend is a Python service module used directly by the Streamlit UI; it is **not an HTTP/REST API** and does not expose FastAPI endpoints.

## Runtime models
- Generation: Ollama model `llama3` (`OLLAMA_MODEL`)
- Embeddings: Ollama model `nomic-embed-text` (`OLLAMA_EMBED_MODEL`)
- Ollama base URL: `http://localhost:11434` by default

Both models must be pulled and available locally.

## Build the document index
Place approved `.md` and `.txt` documents under `data/samples/`, then run:

```bash
python -m scripts.ingest
```

This loads documents, chunks text, obtains embeddings from Ollama, and saves the local index at `data/index/index.json`.

Re-run ingestion whenever source documents change.

## Initialize the assistant

```python
from core.assistant import build_assistant
from core.errors import AppError

assistant = build_assistant()
answer = assistant.ask("How long can I borrow a laptop?")
```

`build_assistant()` loads settings, the local vector index, the prompt template, and creates the Ollama client and retriever.

## Input contract
`Assistant.ask(question: str) -> Answer`
- `question`: non-empty natural-language user question.

## Output contract
`Answer` dataclass:
- `text: str` — generated answer or deterministic no-context message.
- `grounded: bool` — `False` when retrieval returns no chunks above the configured score threshold.
- `sources: list[Source]` — source references for display/citations.
- `generation: GenerationResult | None` — model metrics; `None` if no context was retrieved.
- `retrieval_latency_s: float` — retrieval duration in seconds.
- `prompt_version: str` — prompt identifier and version.

Each `Source` has `ref`, `chunk_id`, `source`, `score`, and `snippet`.

`GenerationResult` includes `text`, `latency_s`, `prompt_tokens`, `completion_tokens`, `tokens_estimated`, `model`, and computed `total_tokens`.

## Error handling
`build_assistant()` / `ask()` may raise `AppError` subclasses:
- `ModelConnectionError`: Ollama unavailable.
- `ModelTimeoutError`: request timed out.
- `ModelResponseError`: model missing, invalid response, or HTTP error.
- `RateLimitError`: generation rate limit reached.
- `IngestionError`: document directory or document read issue.
- `IndexError_`: index missing/corrupt or embedding model mismatch.

UI guidance: catch `AppError`, show a clear error state, and keep the app responsive. For a no-context response, render `answer.text` and indicate that no source-backed answer was found; do not treat it as a server error.

## Configuration
Copy `.env.example` to `.env` only if the team uses a local env-file loader; current implementation reads process environment variables and does not automatically load `.env`. Alternatively export variables in the shell. Never commit `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_MODEL` | `llama3` | Answer-generation model |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `OLLAMA_TIMEOUT_S` | `120` | HTTP timeout |
| `RATE_LIMIT_CALLS` | `5` | Generation calls per window |
| `RATE_LIMIT_WINDOW_S` | `60` | Rate-limit window |
| `CHUNK_SIZE` | `800` | Chunk size in characters |
| `CHUNK_OVERLAP` | `100` | Chunk overlap in characters |
| `TOP_K` | `4` | Maximum retrieved chunks |
| `MIN_SCORE` | `0.25` | Cosine similarity threshold |
| `EMBED_BATCH_SIZE` | `16` | Embedding batch size |
| `DOCS_DIR` | `data/samples` | Source documents |
| `INDEX_PATH` | `data/index/index.json` | Persisted local index |
| `PROMPT_PATH` | `prompts/v1_knowledge_assistant.yaml` | System prompt |

## Test and smoke-test
```bash
python -m pytest tests -q
python -m scripts.ask "How long can I borrow a laptop?"
```
The unit tests use fake embeddings/model responses and do not require Ollama. The CLI smoke test requires Ollama models and a built index.

## Known limitations / handover notes
- Milestone-1 ingestion supports `.md` and `.txt` only.
- The vector index is a simple JSON-backed pure-Python cosine index intended for a small local corpus, not a production-scale vector database.
- `MIN_SCORE` is a starting threshold and must be tuned using representative questions.
- The index must be rebuilt if source documents or the embedding model change.
- Embedding calls are not covered by the generation rate limiter.
- The current `app/ui.py` and `basic ui/app.py` remain on the original baseline wrapper, preserved as `core/legacy_wrapper.py` for compatibility. New RAG code uses `core/wrapper.py`. Varun should integrate the RAG backend through `build_assistant().ask()`; do not mix the legacy dictionary-returning client contract with the new `GenerationResult` contract.
- No REST endpoints are provided in this design. If the team later requires HTTP APIs, that is a separate architecture decision and implementation task.


## Team handover documents
- Frontend integration: [`ui-integration.md`](ui-integration.md)
- Testing handover: [`testing-handover.md`](testing-handover.md)
