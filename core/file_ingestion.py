"""Shared, defensive file ingestion for chat uploads and the RAG indexer.

Extraction is deliberately model-independent. Images are normalized to JPEG and
returned as base64-ready bytes for the vision model; text documents retain
page/slide/sheet boundaries and source metadata.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_SIDE = 1600
MAX_TEXT_CHARS = 100_000
MAX_TABULAR_ROWS = 500
SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx", ".pptx", ".json",
    ".html", ".htm", ".py", ".js", ".java", ".sql", ".yaml", ".yml",
    ".xml", ".log", ".png", ".jpg", ".jpeg", ".webp",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class IngestedFile:
    name: str
    text: str = ""
    image_b64: str | None = None
    content_type: str = "text"
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def sha256(self) -> str:
        return str(self.metadata.get("sha256", ""))


class _TextHTMLParser(HTMLParser):
    BLOCKS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "section"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.skip_depth += 1
        elif self.skip_depth == 0 and tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"} and self.skip_depth:
            self.skip_depth -= 1
        elif self.skip_depth == 0 and tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.skip_depth == 0:
            self.parts.append(data)


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)  # repair line-wrap hyphenation
    text = re.sub(r"[\t\f\v ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _image_to_jpeg(raw: bytes) -> bytes:
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(raw)) as source:
        width, height = source.size
        if width <= 0 or height <= 0 or width * height > 40_000_000:
            raise ValueError("Image dimensions are invalid or exceed the 40-megapixel safety limit.")
        image = ImageOps.exif_transpose(source)
        if getattr(image, "is_animated", False):
            image.seek(0)
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        if image.mode in ("RGBA", "LA"):
            background = Image.new("RGB", image.size, "white")
            alpha = image.getchannel("A") if "A" in image.getbands() else None
            background.paste(image, mask=alpha)
            image = background
        else:
            image = image.convert("RGB")
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=85, optimize=True)
        result = output.getvalue()
        if len(result) > MAX_IMAGE_BYTES:
            output = io.BytesIO()
            image.save(output, format="JPEG", quality=70, optimize=True)
            result = output.getvalue()
        if len(result) > MAX_IMAGE_BYTES:
            raise ValueError("Image remains larger than 8 MB after preprocessing.")
        return result


def _extract_pdf(raw: bytes) -> tuple[str, list[str]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw), strict=False)
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("PDF is password-protected and cannot be read.") from exc
    pages, warnings = [], []
    for number, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text(extraction_mode="layout") or page.extract_text() or ""
        except TypeError:  # compatibility with older pypdf versions
            page_text = page.extract_text() or ""
        page_text = _clean_text(page_text)
        if page_text:
            pages.append(f"[Page {number}]\n{page_text}")
        else:
            warnings.append(f"Page {number} contains no extractable text (possibly scanned). OCR is not enabled for this page.")
    return "\n\n".join(pages), warnings


def _extract_docx(raw: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(raw))
    parts: list[str] = []
    for section_no, section in enumerate(doc.sections, start=1):
        header = _clean_text("\n".join(p.text for p in section.header.paragraphs))
        if header:
            parts.append(f"[Header {section_no}]\n{header}")
    for block in doc.element.body:
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            from docx.text.paragraph import Paragraph
            value = _clean_text(Paragraph(block, doc).text)
            if value:
                parts.append(value)
        elif tag == "tbl":
            from docx.table import Table
            table = Table(block, doc)
            rows = []
            for row in table.rows:
                cells = [_clean_text(cell.text).replace("\n", " / ") for cell in row.cells]
                rows.append(" | ".join(cells))
            if rows:
                parts.append("[Table]\n" + "\n".join(rows))
    for section_no, section in enumerate(doc.sections, start=1):
        footer = _clean_text("\n".join(p.text for p in section.footer.paragraphs))
        if footer:
            parts.append(f"[Footer {section_no}]\n{footer}")
    return "\n\n".join(parts)


def _extract_csv(raw: bytes) -> str:
    decoded = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        raise ValueError("CSV encoding could not be detected.")
    sample = decoded[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(decoded), dialect)
    header = next(reader, None)
    if header is None:
        return ""
    lines = ["Columns: " + " | ".join(header)]
    row_count = 0
    has_more = False
    for row in reader:
        if row_count >= MAX_TABULAR_ROWS:
            has_more = True
            break
        lines.append("Row: " + " | ".join(row))
        row_count += 1
    if has_more:
        lines.append(f"[Truncated after {MAX_TABULAR_ROWS} data rows]")
    return "\n".join(lines)


def _extract_xlsx(raw: bytes) -> str:
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    parts = []
    try:
        for sheet in workbook.worksheets:
            parts.append(f"[Sheet: {sheet.title}]")
            row_count = 0
            for row in sheet.iter_rows(values_only=True):
                values = ["" if value is None else str(value) for value in row]
                if any(value.strip() for value in values):
                    parts.append(" | ".join(values))
                    row_count += 1
                if row_count >= MAX_TABULAR_ROWS:
                    parts.append(f"[Truncated after {MAX_TABULAR_ROWS} non-empty rows]")
                    break
    finally:
        workbook.close()
    return "\n".join(parts)


def _extract_pptx(raw: bytes) -> str:
    from pptx import Presentation

    presentation = Presentation(io.BytesIO(raw))
    parts = []
    for number, slide in enumerate(presentation.slides, start=1):
        slide_parts = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text.strip():
                slide_parts.append(_clean_text(shape.text))
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    slide_parts.append(" | ".join(_clean_text(cell.text) for cell in row.cells))
        try:
            notes = slide.notes_slide.notes_text_frame.text
            if notes and notes.strip():
                slide_parts.append("[Speaker notes]\n" + _clean_text(notes))
        except Exception:
            pass
        if slide_parts:
            parts.append(f"[Slide {number}]\n" + "\n".join(slide_parts))
    return "\n\n".join(parts)


def extract_file_bytes(name: str, raw: bytes) -> IngestedFile:
    """Validate and extract one file. Raises ValueError for unsupported/invalid input."""
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")
    if not raw:
        raise ValueError("File is empty.")
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("File exceeds the 20 MB upload limit.")

    digest = hashlib.sha256(raw).hexdigest()
    meta = {"sha256": digest, "file_size": len(raw), "extension": suffix}
    if suffix in IMAGE_EXTENSIONS:
        processed = _image_to_jpeg(raw)
        return IngestedFile(name, image_b64=base64.b64encode(processed).decode("ascii"),
                            content_type="image", metadata={**meta, "processed_format": "jpeg"})

    warnings: list[str] = []
    if suffix == ".pdf":
        text, warnings = _extract_pdf(raw)
        meta["page_count"] = len(re.findall(r"\[Page \d+\]", text)) + len(warnings)
    elif suffix == ".docx":
        text = _extract_docx(raw)
    elif suffix == ".csv":
        text = _extract_csv(raw)
    elif suffix == ".xlsx":
        text = _extract_xlsx(raw)
    elif suffix == ".pptx":
        text = _extract_pptx(raw)
    elif suffix == ".json":
        parsed = json.loads(raw.decode("utf-8-sig"))
        text = json.dumps(parsed, ensure_ascii=False, indent=2)
    elif suffix in {".html", ".htm"}:
        parser = _TextHTMLParser()
        parser.feed(raw.decode("utf-8-sig", errors="replace"))
        text = "".join(parser.parts)
    else:
        text = raw.decode("utf-8-sig", errors="replace")

    text = _clean_text(text)
    if not text:
        if warnings:
            raise ValueError(
                "No selectable text was found. This PDF may contain scanned pages; "
                "OCR is not enabled in this version. " + " ".join(warnings[:3])
            )
        raise ValueError("No readable text was found in this file.")
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + "\n[Truncated: extracted text limit reached]"
        warnings.append(f"Text was truncated at {MAX_TEXT_CHARS:,} characters.")
    return IngestedFile(name, text=text, metadata=meta, warnings=warnings)


def extract_uploaded_file(uploaded_file) -> IngestedFile:
    return extract_file_bytes(uploaded_file.name, uploaded_file.getvalue())
