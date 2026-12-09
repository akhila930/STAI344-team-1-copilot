

"""Fast tests: no Ollama needed. A fake client uses hashed bag-of-words embeddings."""
import math
import re
import hashlib
import hashlib

import pytest
import requests

from core.assistant import NO_CONTEXT_ANSWER, Assistant, build_user_prompt
from core.config import Settings
from core.errors import (ModelConnectionError, ModelResponseError, ModelTimeoutError, RateLimitError)
from core.wrapper import CappedOllamaClient, GenerationResult
from rag.chunking import chunk_text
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
