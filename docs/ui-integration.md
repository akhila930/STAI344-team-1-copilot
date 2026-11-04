# Frontend Integration Guide (Varun)

## Integration approach

The approved RAG architecture provides a Python service interface, not a REST API. Do not call Ollama directly from the Streamlit UI. The UI should call the application service and render its returned `Answer`.

## Minimal usage

```python
from core.assistant import build_assistant
from core.errors import AppError

assistant = build_assistant()

try:
    answer = assistant.ask(user_question)
    st.markdown(answer.text)

    if answer.grounded:
        for source in answer.sources:
            st.caption(
                f"[{source.ref}] {source.source} "
                f"(similarity: {source.score:.3f})"
            )
    else:
        st.info("No sufficiently relevant source was found.")
except AppError as exc:
    st.error(str(exc))
```

Initialize the assistant once using Streamlit's resource cache rather than rebuilding it on every rerun:

```python
@st.cache_resource
def get_assistant():
    return build_assistant()
```

## UI input/output contract

Input: `question` as a non-empty string.

Output: `Answer`
- `text`: answer text or the deterministic no-context response.
- `grounded`: whether retrieval returned at least one chunk above `MIN_SCORE`.
- `sources`: list of source references (`ref`, `chunk_id`, `source`, `score`, `snippet`).
- `generation`: model metrics or `None` when the model was not called.
- `retrieval_latency_s`: retrieval time in seconds.
- `prompt_version`: prompt identifier/version.

For generated answers, `answer.generation` provides `latency_s`, `prompt_tokens`, `completion_tokens`, `tokens_estimated`, `model`, and `total_tokens`.

## UI states to implement

1. Empty input: do not call the backend.
2. Loading: show a spinner while `assistant.ask()` runs.
3. Grounded answer: display text and source references.
4. No-context answer: display the answer and a neutral “no relevant source found” notice.
5. Backend error: catch `AppError` and show a recoverable error message.
6. Metrics: display model, generation latency, retrieval latency and token counts where available.

## Important compatibility note

The original baseline `app/ui.py` remains available and uses `core.legacy_wrapper.py`. The new RAG backend uses `core.assistant.build_assistant()`. Varun should integrate the RAG service deliberately; do not assume the old wrapper's dictionary response contract is the same as the new `Answer` dataclass.
