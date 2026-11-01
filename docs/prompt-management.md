# Prompt Management and Versioning

**Project:** STAI344 Team 1 — AI Copilot  
**Owner:** Akhila Macherla  
**Status:** Initial convention proposal for team review

## 1. Goal

Define a consistent place, file format, naming approach, versioning policy, and review workflow for prompt templates. This task prepares documentation and a sample template only; it does not integrate a model or change application behavior.

## 2. Current implementation

The starter already contains `prompts/v1_system.yaml`. `app/ui.py` opens that exact file and reads its `system_prompt` field. The existing prompt is a baseline assistant instruction. Preserve its path for compatibility until a separate implementation change is reviewed.

The starter does not currently load the new knowledge-assistant template. Any additional YAML fields in a prompt file are metadata unless future code explicitly consumes them.

## 3. Proposed directory

```text
prompts/
├── v1_system.yaml                 # Existing prompt loaded by the current app
├── v1_knowledge_assistant.yaml    # New draft for future grounded RAG assistant
└── README.md                      # Naming, versioning and maintenance guide
docs/
├── backend-architecture.md        # Backend architecture and folder proposal
└── prompt-management.md            # This prompt-management decision
```

## 4. Template format

Use YAML because the starter already uses PyYAML and a YAML prompt file. A new template should include `version`, `prompt_id`, `author`, `description`, `status`, and `system_prompt`. The system prompt should be a YAML block scalar (`|`) for readability. Avoid adding runtime dependencies.

## 5. Naming and versioning

Use `v<major>_<purpose>.yaml`, e.g. `v1_knowledge_assistant.yaml`. Use lowercase purpose names with underscores. For a material behavior change, create the next version and retain the earlier file in Git. Do not use ambiguous names such as `final.yaml` or `latest.yaml`. Minor typo fixes that do not change behavior may be made in place, with the change described in the commit/PR.

Suggested lifecycle: `draft` → `review` → `approved`. Only use `approved` after team review and, when evaluation cases exist, recorded evaluation evidence.

## 6. Sample prompt intent

The new `v1_knowledge_assistant.yaml` is a placeholder for a future grounded knowledge assistant. It instructs the assistant to use only supplied reference context, acknowledge insufficient evidence, avoid inventing facts or citations, and call out conflicting evidence. These are proposed instructions; they have not yet been evaluated against a RAG pipeline.

## 7. Change and review workflow

1. Make a focused prompt change.
2. Explain the intended behavior and rationale in the pull request/Jira update.
3. Review clarity, evidence grounding, missing-context behavior, and prompt-injection resistance.
4. Compare against a small evaluation set when available; record pass/fail and relevant latency/configuration.
5. Obtain peer review for behavior-changing edits.
6. Merge using the team's normal repository process.

## 8. Compatibility and scope

No changes are made to `app/ui.py`, `core/wrapper.py`, dependencies, or model execution. The existing app continues to use `v1_system.yaml`. The knowledge-assistant template is documentation/preparation only and must be wired into the application in a separate task.

## 9. Acceptance checklist

- [x] Dedicated prompt directory exists (`prompts/`).
- [x] Sample placeholder prompt template added.
- [x] Naming and versioning conventions documented.
- [x] Maintenance README added under `prompts/`.
- [ ] Changes committed and pushed to the shared repository by the team member.
