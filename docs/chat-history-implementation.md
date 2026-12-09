# Chat History and Conversational Memory

## Scope

The current `app/ui.py` is the baseline Streamlit interface. Its UI code expects the dictionary response contract (`text`, `metrics`, or `error`) exposed by `core.legacy_wrapper.CappedOllamaClient`, and uses `prompts/v1_system.yaml`. The uploaded `app/ui.py` imported `core.wrapper.CappedOllamaClient`, whose constructor and `GenerationResult` response do not match that contract. The implementation corrects the import to the legacy wrapper that the baseline UI expects, then adds durable chat history and bounded conversational context without switching to the separate RAG assistant.

## Files added or changed

- `core/storage.py`: SQLite schema and persistence operations for sessions and messages.
- `core/conversation.py`: conversation manager and bounded prompt-context builder.
- `app/ui.py`: conversation sidebar, create/open/rename/delete actions, message rendering and model context.
- `tests/test_conversation.py`: persistence, ordering, isolation, context limits and validation tests.
- `.gitignore`: excludes the local SQLite database and its WAL files.

## Database

The database is created automatically at `data/chat_history.db`. It contains:

- `chat_sessions(session_id, title, created_at, updated_at)`
- `chat_messages(message_id, session_id, role, content, created_at, metadata_json)`

Messages are stored separately from the document knowledge base. Deleting a session cascades to its messages. The database is local to the machine running Streamlit and is ignored by Git.

## Context policy

The UI includes at most the last 10 previous messages in a generation prompt. The current question is appended separately. Context is loaded only for the active session ID, so conversations remain isolated. The full transcript remains in SQLite and is not sent in full to the model.

## Run

From the repository root:

```bash
pip install -r requirements.txt
ollama pull llama3
streamlit run app/ui.py
```

## Test

```bash
python -m pytest tests/ -q
```

The conversation tests use a temporary SQLite database and do not require Ollama. The current RAG/file-ingestion tests also run without a live Ollama server.

## Integration boundary / remaining RAG work

This UI's current baseline backend has no document retriever. Including recent turns in the prompt provides conversational continuity, but it does not perform standalone follow-up query rewriting or fresh evidence retrieval. Those behaviours belong in the separate RAG service (`core/assistant.py` / `rag/retrieval.py`) and should be integrated as a separate, coordinated step if the team expects the full section 4.4 workflow in this UI.
