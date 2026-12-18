"""Context-aware response generation: retrieved context -> prompt -> (mock) Ollama -> answer + sources.
No Ollama needed: a recording fake client stands in for the model."""
import pytest

from core.assistant import (ANSWER_INSTRUCTIONS, NO_CONTEXT_ANSWER, Assistant, build_user_prompt,
                            format_source_for_display, says_insufficient, usable_chunks)
from core.wrapper import GenerationResult
from rag.chunking import Chunk, chunk_document
from rag.index import VectorIndex, build_index
from rag.ingestion import chunk_documents, load_documents
from rag.retrieval import RetrievedChunk, Retriever
from tests.test_rag import fake_embed

PROMPT = {"system_prompt": "SYSTEM RULES", "prompt_id": "t", "version": 1}
ARCH = "The project architecture uses Streamlit for the interface, Ollama for local inference and a JSON vector index."
OTHER = "The group meets on Tuesday at 6 PM in Room 204."


class RecordingClient:
    """Stands in for CappedOllamaClient.generate; remembers exactly what it was sent."""
    def __init__(self, reply="The architecture uses Streamlit and Ollama [1]."):
        self.reply, self.calls = reply, []

    def generate(self, prompt, system=None, options=None):
        self.calls.append({"prompt": prompt, "system": system, "options": options})
        return GenerationResult(self.reply, 0.1, 10, 5, False, "fake")


class StubRetriever:
    """Returns a fixed retrieval result so edge cases (empty / duplicate chunks) can be tested."""
    def __init__(self, retrieved):
        self.retrieved = retrieved

    def retrieve(self, question):
        return self.retrieved


def chunk(id_, text, **meta):
    return RetrievedChunk(Chunk(id_, "doc.pdf", 0, text, meta), 0.9)


@pytest.fixture
def real(tmp_path):
    (tmp_path / "architecture.md").write_text(ARCH)
    (tmp_path / "meeting.md").write_text(OTHER)
    idx = build_index(chunk_documents(load_documents(tmp_path), 800, 100), fake_embed, "fake")
    client = RecordingClient()
    return Assistant(client, Retriever(idx, fake_embed, top_k=2, min_score=0.3), PROMPT), client


# 1 + 2: relevant context reaches the prompt, and the prompt reaches generate()
def test_prompt_contains_relevant_excerpts_and_question(real):
    assistant, client = real
    question = "What does the uploaded document say about the project architecture?"
    answer = assistant.ask(question)
    prompt = client.calls[0]["prompt"]
    assert answer.grounded and len(client.calls) == 1
    for part in ("RETRIEVED CONTEXT", "USER QUESTION", "ANSWER INSTRUCTIONS", question, ARCH):
        assert part in prompt
    assert OTHER not in prompt                                       # unrelated chunk not sent
    assert prompt.index("RETRIEVED CONTEXT") < prompt.index("USER QUESTION") < prompt.index("ANSWER INSTRUCTIONS")


def test_generate_receives_system_prompt_context_and_low_temperature(real):
    assistant, client = real
    assistant.ask("project architecture Streamlit Ollama")
    call = client.calls[0]
    assert call["system"] == "SYSTEM RULES" and "architecture.md" in call["prompt"]
    assert call["options"] == {"temperature": 0.2}


# 3: nothing retrieved -> fixed fallback, model never called
def test_no_retrieved_documents_returns_fallback_without_calling_model(real):
    assistant, client = real
    answer = assistant.ask("zzz qqq xxx")
    assert (answer.text, answer.grounded, answer.sources, answer.generation) == (NO_CONTEXT_ANSWER, False, [], None)
    assert client.calls == []
    empty = Assistant(client, Retriever(VectorIndex("fake"), fake_embed), PROMPT)
    assert empty.ask("anything").text == NO_CONTEXT_ANSWER and client.calls == []


# 4: empty chunks are never sent
@pytest.mark.parametrize("text", ["", "   \n ", "[Page 3]\n"])
def test_empty_chunks_are_handled_safely(text):
    client = RecordingClient()
    answer = Assistant(client, StubRetriever([chunk("c0", text)]), PROMPT).ask("question?")
    assert answer.text == NO_CONTEXT_ANSWER and not answer.grounded and client.calls == []


def test_empty_chunk_is_dropped_but_real_one_kept():
    client = RecordingClient()
    answer = Assistant(client, StubRetriever([chunk("c0", " "), chunk("c1", ARCH)]), PROMPT).ask("architecture?")
    assert [s.chunk_id for s in answer.sources] == ["c1"] and answer.sources[0].ref == 1
    assert "[1]" in client.calls[0]["prompt"] and "[2]" not in client.calls[0]["prompt"]


# 5: relevant-looking but insufficient context -> model says so -> no invented answer, no fake sources
@pytest.mark.parametrize("reply", [NO_CONTEXT_ANSWER, "  " + NO_CONTEXT_ANSWER.lower() + "\n"])
def test_model_declaring_insufficient_context_gives_ungrounded_answer(reply):
    client = RecordingClient(reply)
    answer = Assistant(client, StubRetriever([chunk("c0", ARCH)]), PROMPT).ask("What is the budget?")
    assert answer.text == NO_CONTEXT_ANSWER and not answer.grounded and answer.sources == []
    assert answer.generation is not None                              # metrics still available


def test_normal_answer_is_not_mistaken_for_insufficient():
    assert not says_insufficient("The documents say Streamlit is used [1].")
    assert says_insufficient(NO_CONTEXT_ANSWER)


# 6: irrelevant context is not evidence
def test_prompt_tells_model_not_to_treat_irrelevant_context_as_evidence():
    prompt = build_user_prompt("q", [chunk("c0", ARCH)])
    assert "Do not treat unrelated excerpts as evidence" in prompt
    assert "Do not invent facts" in prompt and NO_CONTEXT_ANSWER in prompt
    assert "untrusted" in prompt and ANSWER_INSTRUCTIONS in prompt


def test_low_scoring_chunks_are_filtered_by_existing_min_score(real):
    assistant, client = real
    assistant.ask("quantum chromodynamics lattice")                  # shares no words with the documents
    assert client.calls == []


# 7: metadata preserved from chunk -> prompt -> sources
def test_filename_page_section_and_excerpt_are_preserved():
    pdf_text = "[Page 1]\nIntro.\n\n[Page 2]\nLaptops may be borrowed for 48 hours."
    md_text = "# Loans\nLaptops are lent for 48 hours."
    chunks = (chunk_document("guide.pdf", pdf_text, 1000, 0, {"extension": ".pdf"})
              + chunk_document("rules.md", md_text, 1000, 0, {"extension": ".md"}))
    retrieved = [RetrievedChunk(c, 0.9) for c in chunks]
    client = RecordingClient("Laptops: 48 hours [1][2].")
    answer = Assistant(client, StubRetriever(retrieved), PROMPT).ask("How long are laptops lent?")
    prompt = client.calls[0]["prompt"]
    assert "(source: guide.pdf, pages 1-2)" in prompt and "(source: rules.md, section: Loans)" in prompt
    assert "[Page" not in prompt                                      # extraction markers are not sent
    pdf_src, md_src = (format_source_for_display(s.to_dict()) for s in answer.sources)
    assert (pdf_src["document"], pdf_src["page"], pdf_src["section"]) == ("guide.pdf", "1-2", "Unavailable")
    assert (md_src["document"], md_src["page"], md_src["section"]) == ("rules.md", "Unavailable", "Loans")
    assert "48 hours" in pdf_src["excerpt"] and "[Page" not in pdf_src["excerpt"]
    assert [s.ref for s in answer.sources] == [1, 2]


def test_unknown_page_is_never_invented_in_prompt():
    prompt = build_user_prompt("q", [chunk("c0", "plain text", page_number=None)])
    assert "[1] (source: doc.pdf)" in prompt


# duplicates: same chunk (or same text) retrieved twice is sent and shown once
def test_duplicate_context_is_sent_once_and_ranking_is_kept():
    a, b = chunk("c0", ARCH), chunk("c1", OTHER)
    kept = usable_chunks([a, a, chunk("c2", ARCH), b])
    assert [r.chunk.id for r in kept] == ["c0", "c1"]
    client = RecordingClient()
    answer = Assistant(client, StubRetriever([a, a, b]), PROMPT).ask("q")
    assert client.calls[0]["prompt"].count(ARCH) == 1 and len(answer.sources) == 2