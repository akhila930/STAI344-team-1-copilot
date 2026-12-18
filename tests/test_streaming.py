"""Streaming generation tests; no live Ollama service is required."""
import json

import pytest

from core.assistant import Assistant
from core.config import Settings
from core.errors import ModelResponseError
from core.wrapper import CappedOllamaClient, GenerationResult
from tests.test_rag import FakeClient, fake_embed
from rag.index import build_index
from rag.ingestion import chunk_documents, load_documents
from rag.retrieval import Retriever


class StreamResponse:
    status_code = 200
    text = ""

    def __init__(self, records):
        self.records = records
        self.closed = False

    def iter_lines(self, decode_unicode=True):
        for record in self.records:
            yield json.dumps(record)

    def close(self):
        self.closed = True


class StreamSession:
    def __init__(self, response):
        self.response = response
        self.payload = None

    def post(self, url, json=None, timeout=None, stream=False):
        self.payload = json
        assert stream is True
        return self.response


def test_wrapper_yields_tokens_then_generation_result():
    response = StreamResponse([
        {"response": "Hello "}, {"response": "world"},
        {"done": True, "prompt_eval_count": 4, "eval_count": 2},
    ])
    session = StreamSession(response)
    client = CappedOllamaClient(Settings(), session=session, clock=iter([1.0, 1.0, 1.2]).__next__)
    events = list(client.generate_stream("Say hello"))
    assert [event["event"] for event in events] == ["token", "token", "completed"]
    assert "".join(e["text"] for e in events if e["event"] == "token") == "Hello world"
    result = events[-1]["result"]
    assert isinstance(result, GenerationResult)
    assert result.text == "Hello world" and result.prompt_tokens == 4 and result.completion_tokens == 2
    assert session.payload["stream"] is True and response.closed


def test_wrapper_rejects_invalid_stream_json():
    class BadResponse(StreamResponse):
        def iter_lines(self, decode_unicode=True):
            yield "not-json"
    client = CappedOllamaClient(Settings(), session=StreamSession(BadResponse([])))
    with pytest.raises(ModelResponseError):
        list(client.generate_stream("hello"))


def make_assistant(tmp_path, client=None):
    (tmp_path / "policy.md").write_text("Employees may carry forward five leave days each year.")
    chunks = chunk_documents(load_documents(tmp_path), 800, 100)
    index = build_index(chunks, fake_embed, "fake-embed")
    retriever = Retriever(index, fake_embed, top_k=2, min_score=0.3)
    return Assistant(client or FakeClient(), retriever, {"system_prompt": "SYS", "prompt_id": "test", "version": 1})


class FakeStreamingClient:
    def __init__(self, text="The policy allows five days. [1]", fail=False):
        self.text, self.fail, self.called = text, fail, False

    def generate_stream(self, prompt, system=None, options=None):
        self.called = True
        if self.fail:
            raise RuntimeError("connection dropped")
        midpoint = max(1, len(self.text) // 2)
        yield {"event": "token", "text": self.text[:midpoint]}
        yield {"event": "token", "text": self.text[midpoint:]}
        yield {"event": "completed", "result": GenerationResult(self.text, 0.2, 10, 8, False, "fake")}


def test_assistant_streams_tokens_and_final_answer(tmp_path):
    client = FakeStreamingClient()
    assistant = make_assistant(tmp_path, client)
    events = list(assistant.ask_stream("How many leave days can be carried forward?"))
    assert events[0]["event"] == "source_metadata"
    assert [e["event"] for e in events[1:-1]] == ["token", "token"]
    final = events[-1]["answer"]
    assert events[-1]["event"] == "completed"
    assert final.text == client.text and final.grounded and final.sources


def test_assistant_does_not_call_model_for_weak_retrieval(tmp_path):
    client = FakeStreamingClient()
    assistant = make_assistant(tmp_path, client)
    events = list(assistant.ask_stream("What is the annual revenue of Mars?"))
    assert events[-1]["event"] == "completed"
    assert not events[-1]["answer"].grounded and not client.called


def test_assistant_reports_interrupted_stream_without_completed_answer(tmp_path):
    assistant = make_assistant(tmp_path, FakeStreamingClient(fail=True))
    events = list(assistant.ask_stream("How many leave days can be carried forward?"))
    assert events[-1]["event"] == "error"
    assert not any(event["event"] == "completed" for event in events)


def test_assistant_replaces_invalid_source_answer_with_refusal(tmp_path):
    assistant = make_assistant(tmp_path, FakeStreamingClient("The policy allows five days. [99]"))
    events = list(assistant.ask_stream("How many leave days can be carried forward?"))
    final = events[-1]["answer"]
    assert events[-1]["event"] == "completed"
    assert not final.grounded and final.guardrail_outcome["stage"] == "source_validation"


def test_legacy_ui_wrapper_streams_text_and_metrics(monkeypatch):
    from core.legacy_wrapper import CappedOllamaClient as LegacyClient

    class LegacyResponse(StreamResponse):
        def raise_for_status(self):
            return None

    response = LegacyResponse([
        {"response": "Streaming "}, {"response": "works."},
        {"done": True, "prompt_eval_count": 6, "eval_count": 3},
    ])
    monkeypatch.setattr("core.legacy_wrapper.requests.post", lambda *args, **kwargs: response)
    events = list(LegacyClient().generate_stream("hello", "system"))
    assert [event["event"] for event in events] == ["token", "token", "completed"]
    assert events[-1]["text"] == "Streaming works."
    assert events[-1]["metrics"]["simulated_prompt_tokens"] == 6
    assert response.closed


def test_legacy_ui_wrapper_reports_stream_error_without_completion(monkeypatch):
    from core.legacy_wrapper import CappedOllamaClient as LegacyClient

    class BrokenResponse:
        def raise_for_status(self):
            return None

        def iter_lines(self, decode_unicode=True):
            yield json.dumps({"error": "model stopped"})

        def close(self):
            pass

    monkeypatch.setattr("core.legacy_wrapper.requests.post", lambda *args, **kwargs: BrokenResponse())
    events = list(LegacyClient().generate_stream("hello"))
    assert events[-1]["event"] == "error"
    assert not any(event["event"] == "completed" for event in events)
