

"""Fast tests: no Ollama needed. A fake client uses hashed bag-of-words embeddings."""
import math
import re
import hashlib
import hashlib

import pytest
import requests

from core.assistant import NO_CONTEXT_ANSWER, Assistant, build_user_prompt, format_source_for_display
from core.config import Settings
from core.errors import (ModelConnectionError, ModelResponseError, ModelTimeoutError, RateLimitError)
from core.wrapper import CappedOllamaClient, GenerationResult
from rag.chunking import chunk_document, chunk_text
from rag.index import VectorIndex, build_index
from rag.ingestion import chunk_documents, load_documents
from rag.retrieval import Retriever


def fake_embed(texts, dims=8192):
    """Stable test-only token hashing; avoids Python's per-process randomized hash()."""
    out = []
    for t in texts:
        v = [0.0] * dims
        for w in re.findall(r"[a-z]+", t.lower()):
            slot = int.from_bytes(hashlib.sha256(w.encode("utf-8")).digest()[:4], "big") % dims
            v[slot] += 1.0
        out.append(v)
    return out


class FakeClient:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, system=None, options=None):
        self.calls.append((prompt, system))
        return GenerationResult("Answer [1]", 0.1, 10, 5, False, "fake")

    embed = staticmethod(fake_embed)


# ---------- chunking ----------
def test_chunking_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text(text, size=200, overlap=40)
    assert len(chunks) > 1 and all(len(c) <= 200 for c in chunks)
    assert chunks[0].split()[-1] in chunks[1]  # overlap carries context forward


def test_chunking_validates_and_handles_empty():
    assert chunk_text("   ") == []
    with pytest.raises(ValueError):
        chunk_text("abc", size=10, overlap=10)


# ---------- index / retrieval / assistant ----------
@pytest.fixture
def assistant(tmp_path):
    (tmp_path / "a.md").write_text("Laptops may be borrowed for 48 hours from the library.")
    (tmp_path / "b.md").write_text("The group meets on Tuesday at 6 PM in Room 204.")
    chunks = chunk_documents(load_documents(tmp_path), 800, 100)
    idx = build_index(chunks, fake_embed, "fake-embed")
    client = FakeClient()
    retr = Retriever(idx, fake_embed, top_k=2, min_score=0.3)
    return Assistant(client, retr, {"system_prompt": "SYS", "prompt_id": "t", "version": 1}), client


def test_grounded_answer_has_sources(assistant):
    a, client = assistant
    ans = a.ask("How long can laptops be borrowed from the library?")
    assert ans.grounded and ans.sources[0].source == "a.md"
    assert "Reference context" in client.calls[0][0] and client.calls[0][1] == "SYS"


def test_unanswerable_skips_model(assistant):
    a, client = assistant
    ans = a.ask("zzz qqq xxx")
    assert not ans.grounded and ans.text == NO_CONTEXT_ANSWER and client.calls == []


def test_index_roundtrip(tmp_path, assistant):
    a, _ = assistant
    p = tmp_path / "idx" / "index.json"
    a.retriever.index.save(p)
    loaded = VectorIndex.load(p)
    assert len(loaded) == len(a.retriever.index) and loaded.embed_model == "fake-embed"


def test_prompt_marks_context_untrusted(assistant):
    a, _ = assistant
    r = a.retriever.retrieve("laptops library")
    assert "untrusted" in build_user_prompt("q", r)


# ---------- wrapper ----------
class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._b, self.text = status, body or {}, "err"

    def json(self):
        return self._b


class Sess:
    def __init__(self, resp=None, exc=None):
        self.resp, self.exc = resp, exc

    def post(self, url, json=None, timeout=None):
        if self.exc:
            raise self.exc
        return self.resp


def client_with(sess, **kw):
    return CappedOllamaClient(Settings(**kw), session=sess, clock=lambda: 0.0)


def test_wrapper_success_uses_real_token_counts():
    c = client_with(Sess(Resp(body={"response": " hi ", "prompt_eval_count": 7, "eval_count": 3})))
    r = c.generate("hello")
    assert r.text == "hi" and r.total_tokens == 10 and not r.tokens_estimated


def test_wrapper_typed_errors():
    with pytest.raises(ModelConnectionError):
        client_with(Sess(exc=requests.exceptions.ConnectionError())).generate("x")
    with pytest.raises(ModelTimeoutError):
        client_with(Sess(exc=requests.exceptions.ReadTimeout())).generate("x")
    with pytest.raises(ModelResponseError):
        client_with(Sess(Resp(status=404))).generate("x")


def test_wrapper_rate_limit():
    c = client_with(Sess(Resp(body={"response": "ok"})), rate_limit_calls=2)
    c.generate("a"); c.generate("b")
    with pytest.raises(RateLimitError):
        c.generate("c")


def test_embed_validates_payload():
    c = client_with(Sess(Resp(body={"embeddings": [[1.0, 0.0]]})))
    assert c.embed(["a"]) == [[1.0, 0.0]]
    with pytest.raises(ModelResponseError):
        c.embed(["a", "b"])  # count mismatch


# ---------- SCRUM-61: source metadata (page, section, excerpt) ----------
def test_pdf_chunks_keep_real_page_numbers_and_excerpt_has_no_marker():
    text = "[Page 1]\nIntro text about onboarding.\n\n[Page 2]\nLaptops may be borrowed for 48 hours."
    chunks = chunk_document("guide.pdf", text, 40, 0, {"extension": ".pdf"})
    laptop = next(c for c in chunks if "Laptops" in c.text)
    assert laptop.metadata["page_number"] == 2 and laptop.metadata["page_end"] == 2
    assert chunks[0].metadata["page_number"] == 1
    assert chunks[0].metadata["section"] is None


def test_chunk_spanning_pages_records_range_and_non_pdf_has_no_page():
    text = "[Page 1]\n" + "a " * 20 + "\n\n[Page 2]\n" + "b " * 20
    spanning = chunk_document("x.pdf", text, 1000, 0, {"extension": ".pdf"})[0]
    assert (spanning.metadata["page_number"], spanning.metadata["page_end"]) == (1, 2)
    # a .txt that merely contains the words "[Page 5]" must not get a page number
    txt = chunk_document("n.txt", "[Page 5]\nhello", 100, 0, {"extension": ".txt"})[0]
    assert "page_number" not in txt.metadata
    assert format_source_for_display({"source": "n.txt"})["page"] == "Unavailable"


def test_markdown_section_is_taken_from_nearest_heading():
    text = "# Loans\nLaptops are lent for 48 hours.\n\n## Meetings\nThe group meets on Tuesday."
    chunks = chunk_document("a.md", text, 40, 0, {"extension": ".md"})
    assert next(c for c in chunks if "Laptops" in c.text).metadata["section"] == "Loans"
    assert next(c for c in chunks if "Tuesday" in c.text).metadata["section"] == "Meetings"


def test_answer_sources_are_structured_and_match_retrieved_text(assistant):
    a, client = assistant
    ans = a.ask("How long can laptops be borrowed from the library?")
    src = ans.sources[0]
    assert src.source == "a.md" and src.page_number is None and "48 hours" in src.excerpt
    d = src.to_dict()  # plain dict stored with the chat message
    assert d["excerpt"] == src.excerpt and d["chunk_id"] == src.chunk_id
    assert len({s.chunk_id for s in ans.sources}) == len(ans.sources)  # no duplicates


def test_format_source_fallbacks_never_invent_values():
    info = format_source_for_display({"source": "", "page_number": None, "section": None, "excerpt": "  "})
    assert info == {"document": "Unknown document", "page": "Unavailable",
                    "section": "Unavailable", "excerpt": ""}
    assert format_source_for_display({"source": "a.pdf", "page_number": 3})["page"] == "3"
    assert format_source_for_display({"source": "a.pdf", "page_number": 3, "page_end": 4})["page"] == "3-4"


def test_real_pdf_page_survives_ingest_index_and_retrieval(tmp_path):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    pdf = canvas.Canvas(str(tmp_path / "handbook.pdf"))
    pdf.drawString(72, 700, "Welcome to the handbook.")
    pdf.showPage()
    pdf.drawString(72, 700, "Laptops may be borrowed for 48 hours from the library.")
    pdf.showPage()
    pdf.save()
    chunks = chunk_documents(load_documents(tmp_path), 60, 0)
    idx = build_index(chunks, fake_embed, "fake-embed")
    path = tmp_path / "idx.json"
    idx.save(path)  # page metadata must survive the JSON index
    retr = Retriever(VectorIndex.load(path), fake_embed, top_k=1, min_score=0.3)
    ans = Assistant(FakeClient(), retr, {"system_prompt": "S"}).ask("laptops borrowed 48 hours library")
    assert ans.sources[0].source == "handbook.pdf" and ans.sources[0].page_number == 2
    assert "[Page" not in ans.sources[0].excerpt and "48 hours" in ans.sources[0].excerpt