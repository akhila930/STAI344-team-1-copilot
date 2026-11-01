# Backend Architecture and Project Folder Structure
**Project:** STAI344 Team 1 — AI Copilot  
**Owner:** Akhila Macherla  
**Status:** Initial architecture proposal for team review  
**Basis:** Inspection of the supplied starter repository and the team's Backend & AI Technology Research document

## 1. Purpose and scope

This document records the current architecture, the technology choices already present in the starter repository, and a small, incremental folder structure for the first milestone: a grounded knowledge assistant using retrieval-augmented generation (RAG).

The immediate goal is to organize future work without prematurely adding a new backend framework, a new orchestration framework, or a vector database. Existing working components should be retained until the team has a concrete requirement to change them.

## 2. Repository inspection: current state

The supplied repository contains:

```text
STAI344-team-1-copilot/
├── app/
│   └── ui.py
├── core/
│   └── wrapper.py
├── prompts/
│   └── v1_system.yaml
├── evals/
│   └── test_guardrails.py
├── requirements.txt
└── README.md
```

### Existing components

| Path | Current responsibility | Architecture note |
|---|---|---|
| `app/ui.py` | Streamlit UI, loads YAML system prompt, calls `CappedOllamaClient`, displays response and metrics | Keep as the initial UI entry point. Over time, move non-UI orchestration out of this file. |
| `core/wrapper.py` | Calls local Ollama `/api/generate`, applies a rolling five-calls-per-minute limit, returns text and basic latency/token estimates | Reuse as the model boundary. Later improve typed errors, timeouts, configuration, and testability. |
| `prompts/v1_system.yaml` | Stores prompt version, author, description, and system prompt | Keep prompts externalized and version-controlled. |
| `evals/test_guardrails.py` | Sends one adversarial prompt and checks that the system prompt is not returned | Preserve as a starting evaluation; add deterministic tests that do not require a running model. |
| `requirements.txt` | Pins Streamlit 1.32.2, Requests 2.31.0, PyYAML 6.0.1, and pytest 8.1.1 | Do not add libraries without a documented need and compatibility check. |
| `README.md` | Setup, architecture overview, stack, troubleshooting, roadmap | Update when the architecture or setup changes. |

### Important current-state limitations

- The UI reads `prompts/v1_system.yaml` using a relative path, so the README correctly instructs users to launch Streamlit from the repository root.
- The wrapper catches `requests.exceptions.ConnectionError`, but it does not currently set an explicit request timeout or return a consistent typed error for every failure.
- Token counts are simulated from word counts; they are estimates, not actual model-tokenizer counts.
- The current guardrail test invokes the live local model and therefore needs Ollama and the configured model to be available.
- No separate HTTP API service, RAG ingestion/retrieval implementation, vector database, embedding model, Pydantic schema, or separate configuration module is present in the supplied files.
- The repository README describes the intended baseline; actual implementation should be verified against the source files when changes are made.

## 3. Technology stack: baseline decisions

| Concern | Current / recommended decision | Status and rationale |
|---|---|---|
| Language/runtime | Python 3.10+ as stated in the README; use the starter's environment | Existing project baseline |
| User interface | Streamlit 1.32.2 | Already pinned and used in `app/ui.py`; do not replace for this milestone |
| LLM runtime | Ollama local server with `llama3` as the wrapper default | Already implemented; confirm model availability and hardware with the team |
| Model access | Reuse `CappedOllamaClient` in `core/wrapper.py` | Existing rate limit, request handling, and response metrics make this the current integration boundary |
| HTTP client | Requests 2.31.0 | Already pinned and used by the wrapper |
| Prompt/config file parsing | PyYAML 6.0.1 | Already pinned and used for `v1_system.yaml` |
| Prompt versioning | YAML files under `prompts/` | Existing convention; keep prompts out of UI logic |
| Tests | pytest 8.1.1 | Already pinned; expand tests as features are introduced |
| Backend framework | Keep Streamlit as the current application entry point; do not add FastAPI yet | No separate API service is present or currently required by the starter code. Revisit only if a separately deployed API is needed. |
| RAG orchestration | Start with small, explicit Python modules/functions | Keeps each stage understandable and testable; avoid LangChain/LlamaIndex until there is a demonstrated need |
| Document parsing | Not selected yet | Choose only after confirming the file types required for milestone 1 |
| Chunking | Not implemented; keep chunk size and overlap configurable when added | Avoid locking in values before sample documents and evaluation questions exist |
| Embeddings/vector store | Not selected; inspect dependencies and agree on a small benchmark before choosing | No vector store or embedding library is present in the supplied repository |
| Structured outputs | Consider Pydantic only when a typed output contract is needed and Python compatibility is confirmed | Not currently installed or used |
| Secrets/configuration | Use environment variables for values that vary by machine; do not commit secrets | Keep local model settings configurable in a later change |
| Evaluation data | Add a small version-controlled dataset when RAG evaluation begins | No separate evaluation dataset exists in the supplied files |

**Decision principle:** Existing components are confirmed; new libraries and future modules in this document are proposals, not existing implementation.

## 4. Proposed incremental folder structure

This is the recommended target structure for the next few milestones. Create new folders only when the corresponding code is added; do not create empty modules merely to make the tree look complete.

```text
STAI344-team-1-copilot/
├── app/
│   └── ui.py                    # Streamlit entry point and presentation layer
├── core/
│   ├── wrapper.py               # Existing Ollama client boundary
│   ├── config.py                # Future: central configuration loading
│   ├── errors.py                # Future: shared application/model error types
│   └── assistant.py             # Future: coordinate retrieval + prompt + model call
├── rag/                          # Future: RAG-only logic
│   ├── ingestion.py             # Load supported source files and metadata
│   ├── chunking.py               # Split text into configurable chunks
│   ├── retrieval.py               # Retrieve relevant chunks with source identifiers
│   └── index.py                   # Future adapter around selected local vector store
├── prompts/
│   └── v1_system.yaml            # Existing versioned baseline prompt
├── data/
│   ├── samples/                   # Small, approved sample documents for development
│   └── evals/                     # Future, versioned question/expected-behavior data
├── evals/
│   └── test_guardrails.py         # Existing model-backed guardrail test
├── tests/                         # Future fast unit tests for logic and error paths
├── docs/
│   ├── backend-architecture.md    # This document
│   └── decisions.md               # Future short record of team-approved decisions
├── requirements.txt
├── .env.example                   # Future: names/placeholders only; no secrets
├── .gitignore                     # Ensure local env files and generated data are ignored
└── README.md
```

### Folder and file responsibilities

- `app/`: presentation layer only—input, output, loading and error display. It should not become the home for document parsing or retrieval algorithms.
- `core/`: application coordination, model boundary, configuration, and shared error handling.
- `rag/`: future retrieval pipeline stages, kept separate so ingestion, chunking, and retrieval can be tested independently.
- `prompts/`: versioned YAML prompt templates and instructions. Prompt changes should be reviewable in Git.
- `data/samples/`: small, non-sensitive sample documents approved for development. Do not commit private or copyrighted course/client documents without permission.
- `data/evals/`: future evaluation cases; keep expected behavior and source identifiers where practical.
- `evals/`: evaluation scripts and model-level checks, including the existing guardrail test.
- `tests/`: fast unit tests for parsing, chunking, configuration, and error handling that do not require a live model.
- `docs/`: architecture and concise technical decisions.
- `.env.example`: documents configuration variable names and safe example values only. Actual `.env` files and credentials must not be committed.

## 5. Proposed request flow

### Current baseline flow

1. User enters a question in `app/ui.py`.
2. The UI loads `prompts/v1_system.yaml`.
3. The UI calls `CappedOllamaClient.generate(...)`.
4. The wrapper checks its rate limit and sends a request to Ollama.
5. The UI displays the answer or an error, plus latency and estimated token counts.

### First RAG milestone (future flow)

1. The UI receives a user question.
2. A future `core/assistant.py` coordinates the request.
3. A future RAG ingestion/indexing process prepares approved documents and preserves source metadata.
4. A future `rag/retrieval.py` finds relevant chunks for the question.
5. The prompt assembly step combines the versioned system instructions, question, and retrieved context.
6. The existing Ollama wrapper generates the answer.
7. The assistant returns the answer and source references; the UI renders them.
8. Evaluation records grounding, relevance, unanswerable-question behavior, latency, and pass/fail.

The future RAG stages are a design proposal and are not implemented in the supplied repository.

## 6. Suggested implementation order

1. **This task:** commit this architecture document and get team feedback.
2. Add lightweight tests for the current wrapper's success/error handling without requiring Ollama where possible.
3. Move repeated configuration/path assumptions into a small configuration helper only when needed.
4. Agree on supported document types and assemble a small approved sample set.
5. Implement and test document loading and chunking as separate stages.
6. Compare a lightweight retrieval/vector-store option using representative questions before choosing a dependency.
7. Connect retrieval to prompt assembly and the existing wrapper only after the stages can be tested independently.
8. Expand grounding, unanswerable-question, safety, and latency evaluations.

## 7. Quality, safety, and maintainability guidelines

- Keep model calls behind the existing wrapper; do not make raw HTTP calls from UI code.
- Do not place prompts directly inside `ui.py`; retain versioned prompt files.
- Preserve source metadata through ingestion and retrieval so answers can be traced to evidence.
- Instruct the assistant to state when the supplied context does not support an answer.
- Add explicit network timeouts and consistent error handling before relying on the wrapper in broader workflows.
- Keep fast unit tests separate from model-backed evaluations that require Ollama.
- Record model name, prompt version, configuration, latency, and evaluation outcome for repeatable experiments.
- Do not commit API keys, local `.env` files, private documents, or machine-specific generated artifacts.
- Add dependencies only when the milestone requires them and document the reason.

## 8. Open questions for team review

1. Is `llama3` the agreed baseline model, and what hardware constraints must be supported?
2. Which file types must the first RAG milestone ingest?
3. Should retrieval remain local, and what are the constraints on document privacy and storage?
4. Which retrieval/vector-store option performs adequately on the team's sample questions?
5. What latency target and evaluation pass criteria will be used?
6. Is a separate API service actually needed later, or is Streamlit calling the application layer sufficient for the course milestone?
7. Which output fields, if any, require schema validation in the first milestone?

## 9. Completion checklist for Jira

- [ ] Reviewed the supplied starter repository and dependency file.
- [ ] Documented current components separately from proposed future modules.
- [ ] Recorded the incremental folder structure and file responsibilities.
- [ ] Documented current and future request flows.
- [ ] Listed decisions still requiring team agreement.
- [ ] Saved this file at `docs/backend-architecture.md`.
- [ ] Shared it with the team and requested review.
- [ ] Updated the README only if the team approves a corresponding implementation change.

## 10. Source basis and limitations

This document is based on the uploaded starter repository files (`README.md`, `app/ui.py`, `core/wrapper.py`, `prompts/v1_system.yaml`, `evals/test_guardrails.py`, and `requirements.txt`) and the earlier Backend & AI Technology Research document. Recommendations are identified as future proposals. No claim is made that the proposed RAG modules, vector store, FastAPI, Pydantic, or additional configuration modules already exist.
