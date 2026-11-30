# Testing Handover (Palak)

## What is included

- `tests/test_rag.py`: fast automated tests for chunking, ingestion, indexing, retrieval, assistant behavior, prompt context marking, wrapper response handling, timeouts, connection errors, rate limiting, and embedding payload validation.
- Tests use a fake client/embeddings for the RAG behavior and do not require a running Ollama server.
- The test suite currently passes: **10 passed** in the prepared handover workspace.

## Run automated tests

From the repository root:

```bash
python -m pytest tests -q
```

## Local integration prerequisites

For real end-to-end testing, install/run Ollama and pull both configured models:

```bash
ollama pull llama3
ollama pull nomic-embed-text
```

Ensure the Ollama service is running, then add approved Markdown or text documents to `data/samples/`.

Build or refresh the index:

```bash
python -m scripts.ingest
```

Run a real query:

```bash
python -m scripts.ask "How long can I borrow a laptop?"
```

## Suggested manual test cases

1. Ask a question directly answered by a sample document; confirm answer and source reference.
2. Ask an unrelated question; confirm the deterministic no-context response and that no generation call is made.
3. Stop Ollama and ask a question; confirm a readable connection error.
4. Stop Ollama during ingestion; confirm the ingestion command reports the model/service error.
5. Add a new `.md` file, rebuild the index, and verify that its content can be retrieved.
6. Try an unsupported file type; confirm it is not ingested.
7. Change the embedding model after index creation; confirm the backend reports an embedding-model mismatch and instructs the user to rebuild the index.
8. Exercise the generation rate limit and confirm a recoverable rate-limit error.

## Known limitations

- Ingestion currently supports `.md` and `.txt` only.
- The JSON vector index is intended for a small local corpus, not production-scale data.
- `MIN_SCORE=0.25` is a starting threshold; evaluate it on representative questions before treating it as final.
- Embedding requests are not rate-limited by the current wrapper.
- Real Ollama end-to-end execution was not run in this preparation environment. Palak should validate it on a machine with Ollama and the two models installed.
