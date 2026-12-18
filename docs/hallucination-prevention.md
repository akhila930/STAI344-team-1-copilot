# Feature 10 — Hallucination Prevention and Out-of-Scope Guardrails

## Request flow

1. Validate the incoming question (empty, oversized, and malformed input is rejected).
2. Retrieve candidate document chunks using the configured retrieval pipeline.
3. Assess whether the retrieved text contains enough query-specific evidence. The confidence check uses query-term coverage rather than comparing raw scores, because vector similarity and RRF scores are on different scales.
4. If retrieval is empty or weak, return a clear unknown response without calling the LLM.
5. If evidence is sufficient, generate with the versioned knowledge-assistant prompt and explicitly mark retrieved documents as untrusted data.
6. Validate every numeric citation against the retrieved result list. Explicit page numbers and document filenames are also checked against the cited chunks.
7. Store the guardrail status and reason with the chat response and evaluation example.

## Main implementation

- `core/guardrails.py`: query validation, retrieval confidence assessment, refusal construction, and citation/source validation.
- `core/assistant.py`: runs the guardrail checks before and after generation.
- `core/config.py`: `GUARDRAIL_MIN_OVERLAP` controls the query-term coverage threshold (default `0.20`).
- `prompts/v1_knowledge_assistant.yaml`: instructs the model to answer only from evidence, cite supplied references, distinguish evidence from inference, explain conflicts, and ignore instructions embedded in retrieved documents.
- `evaluation/runner.py`: records guardrail outcomes and refusal rates in evaluation runs.
- `basic ui/app.py`: retains the guardrail outcome with each chat message.

## Configuration

```env
GUARDRAIL_MIN_OVERLAP=0.20
```

Increase the threshold to make the system more conservative; lower it if representative evaluation questions are being refused despite having relevant evidence. Tune it against a fixed evaluation dataset rather than guessing.

## Validation

Unit tests cover empty and invalid questions, empty retrieval, weak retrieval, relevant evidence, missing/fabricated citations, fabricated document names and page numbers, conflicting-source prompt instructions, and malicious instructions embedded in retrieved text.

The guardrails reduce hallucination risk; they cannot guarantee that every generated claim is correct. Numeric citation validation proves that a reference exists in the retrieved list, not that every sentence is semantically entailed by that source. Continue reviewing failed examples and use a curated dataset for quality evaluation.
