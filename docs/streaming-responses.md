# Feature 11 – Streaming Responses

The Ollama wrapper exposes `CappedOllamaClient.generate_stream()` while retaining the existing `generate()` API. It yields `token` events followed by a `completed` event containing the same `GenerationResult` structure used by non-streaming generation.

`Assistant.ask_stream(question, conversation_id=None)` performs query validation, retrieval, and retrieval-confidence checks before model generation. It emits `source_metadata`, then token events, then a `completed` event containing the final source-validated `Answer`. Failures emit an `error` event and never emit a completed answer.

The Streamlit RAG chat path renders token events progressively. It stores only the final completed answer; if generation is interrupted, it stores an error message rather than partial generated text. The existing non-streaming `generate()` and `Assistant.ask()` methods remain available.

Run tests with `pytest tests/test_streaming.py -q`. Live streaming requires a running Ollama service and a locally available model.
