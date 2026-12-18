"""Load and validate fixed JSON evaluation datasets."""
import json
from pathlib import Path


class DatasetError(ValueError):
    pass


def load_dataset(path: str | Path) -> dict:
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Could not read evaluation dataset '{path}': {exc}") from exc

    if isinstance(payload, list):
        payload = {"dataset_name": path.stem, "examples": payload}
    if not isinstance(payload, dict) or not isinstance(payload.get("examples"), list):
        raise DatasetError("Dataset must be a JSON object with an 'examples' list.")
    if not payload["examples"]:
        raise DatasetError("Evaluation dataset contains no examples.")

    cleaned = []
    for number, item in enumerate(payload["examples"], start=1):
        if not isinstance(item, dict):
            raise DatasetError(f"Example {number} must be a JSON object.")
        question = item.get("question")
        expected_document = item.get("expected_document")
        expected_answer = item.get("expected_answer", "")
        if not isinstance(question, str) or not question.strip():
            raise DatasetError(f"Example {number} is missing a non-empty 'question'.")
        if not isinstance(expected_document, str) or not expected_document.strip():
            raise DatasetError(f"Example {number} is missing 'expected_document'.")
        if not isinstance(expected_answer, str):
            raise DatasetError(f"Example {number}: 'expected_answer' must be a string.")
        page = item.get("expected_page")
        if page is not None and (not isinstance(page, int) or page < 1):
            raise DatasetError(f"Example {number}: 'expected_page' must be a positive integer.")
        cleaned.append({
            "question": question.strip(),
            "expected_answer": expected_answer.strip(),
            "expected_document": expected_document.strip(),
            "expected_page": page,
        })
    return {"dataset_name": str(payload.get("dataset_name") or path.stem), "examples": cleaned}
