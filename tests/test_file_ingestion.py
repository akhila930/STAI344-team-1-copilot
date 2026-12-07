import base64
import io

import pytest
from PIL import Image

from core.file_ingestion import extract_file_bytes
from rag.ingestion import chunk_documents, load_documents


def test_text_ingestion_cleans_whitespace_and_hyphenation():
    result = extract_file_bytes("notes.txt", b"This is para-\ngraph.\r\n\r\nSecond   line.")
    assert "paragraph." in result.text
    assert "Second line." in result.text
    assert result.metadata["sha256"]


def test_csv_ingestion_preserves_header_and_rows():
    result = extract_file_bytes("records.csv", b"name;score\nAsha;10\nRavi;12\n")
    assert "Columns: name | score" in result.text
    assert "Row: Asha | 10" in result.text


def test_image_ingestion_normalizes_to_jpeg_base64():
    buffer = io.BytesIO()
    Image.new("RGBA", (32, 24), (255, 0, 0, 128)).save(buffer, format="PNG")
    result = extract_file_bytes("sample.png", buffer.getvalue())
    decoded = base64.b64decode(result.image_b64)
    assert result.content_type == "image"
    assert decoded[:2] == b"\xff\xd8"
    assert result.metadata["processed_format"] == "jpeg"


def test_unsupported_and_empty_files_are_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        extract_file_bytes("payload.exe", b"x")
    with pytest.raises(ValueError, match="empty"):
        extract_file_bytes("notes.txt", b"")


def test_rag_ingestion_supports_docx_and_metadata(tmp_path):
    from docx import Document as WordDocument

    doc = WordDocument()
    doc.add_heading("Policy", level=1)
    doc.add_paragraph("Employees receive 20 days of annual leave.")
    path = tmp_path / "policy.docx"
    doc.save(path)

    loaded = load_documents(tmp_path)
    chunks = chunk_documents(loaded, 500, 50)
    assert len(loaded) == 1
    assert "annual leave" in loaded[0].text
    assert chunks[0].metadata["extension"] == ".docx"


def test_legacy_ollama_wrapper_forwards_image_payload(monkeypatch):
    from core.legacy_wrapper import CappedOllamaClient

    captured = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": "A cat", "total_duration": 1_000_000}

    def fake_post(url, json, timeout):
        captured.update(json)
        return Response()

    monkeypatch.setattr("core.legacy_wrapper.requests.post", fake_post)
    client = CappedOllamaClient(model_name="llava")
    result = client.generate("Describe this", images=["ZmFrZQ=="])

    assert captured["images"] == ["ZmFrZQ=="]
    assert result["text"] == "A cat"
