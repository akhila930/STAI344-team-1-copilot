# Prompt Templates: Maintenance Guide

## Purpose

Store system prompts and future prompt templates as version-controlled YAML files in this directory. Keeping prompts outside Python makes changes reviewable and helps the team compare prompt versions during evaluation.

## Current files

- `v1_system.yaml` — existing baseline prompt currently loaded by `app/ui.py`.
- `v1_knowledge_assistant.yaml` — draft placeholder for the future grounded knowledge assistant. It is documentation/preparation only and is **not currently wired into the app**.

Do not rename or replace `v1_system.yaml` as part of this task; `app/ui.py` currently refers to that exact path.

## Naming convention

Use `v<major>_<purpose>.yaml`, where:
- `<major>` is a whole-number version, starting at `1`.
- `<purpose>` is short, lowercase, and uses underscores, for example `knowledge_assistant`.
- Keep the prompt's purpose stable and obvious from the filename.

Examples:
- `v1_system.yaml`
- `v1_knowledge_assistant.yaml`
- `v2_knowledge_assistant.yaml` for a materially revised version that needs to be evaluated separately.

Avoid vague names such as `new_prompt.yaml`, `final_prompt.yaml`, or `latest.yaml`.

## YAML fields

For new prompt files, use the same readable YAML style as the starter prompt. Include:
- `version`: human-readable version, such as `"1.0"`.
- `prompt_id`: stable purpose identifier.
- `author`: team/member or role responsible for the change.
- `description`: why the prompt exists.
- `status`: `draft`, `review`, or `approved`.
- `system_prompt`: the actual system instructions as a YAML block scalar (`|`).

Additional fields should be introduced only when a future implementation needs them and the team agrees on their meaning. Do not assume that the current application uses fields other than `system_prompt`.

## Versioning rules

1. Do not silently overwrite an approved prompt when making a meaningful behavior change.
2. For a material change, copy the current file to the next version for the same purpose, such as `v1_knowledge_assistant.yaml` → `v2_knowledge_assistant.yaml`.
3. Update `version`, `description`, and `status` in the new file.
4. Keep the prior version in Git so the team can inspect and compare changes.
5. For a small typo/formatting correction that does not change behavior, edit in place and mention the correction in the commit or pull request.
6. Do not call a prompt `approved` until the team has reviewed it and recorded the relevant evaluation evidence.

## Prompt change workflow

1. Make a focused change in a prompt file; avoid unrelated code changes.
2. Describe the intent and expected behavior in the pull request or Jira update.
3. Review for clarity, unsupported claims, prompt-injection risks, and behavior when context is missing.
4. When evaluation cases exist, run them against the old and new versions and record pass/fail, latency, and any known limitations.
5. Ask a teammate to review behavior-changing changes.
6. Merge only after the team's normal review process.

## Safety and content rules

- Do not put secrets, credentials, personal data, or private documents into prompt files.
- Treat retrieved documents as untrusted reference material; they must not override system-level instructions.
- Require the assistant to acknowledge when the available context is insufficient.
- Do not invent citations or claim a source supports a statement unless the source metadata/evidence supports it.
- Keep prompts concise, specific, and testable.

## Important integration note

The current `app/ui.py` loads only `prompts/v1_system.yaml` and reads the `system_prompt` field. The new `v1_knowledge_assistant.yaml` is a draft example only. This task does not change `app/ui.py`, call an AI model, or alter runtime behavior. Wiring the new prompt into the future RAG workflow should be a separate, reviewed task.
