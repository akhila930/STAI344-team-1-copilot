import json
from dataclasses import replace
from pathlib import Path

import pytest

from core.config import Settings
from core.wrapper import GenerationResult
from evaluation.dataset import DatasetError, load_dataset
from evaluation.metrics import retrieval_metrics, token_f1
from evaluation.reporting import get_run, list_runs
from evaluation.runner import run_evaluation
from rag.chunking import Chunk
from rag.index import VectorIndex
from rag.retrieval import RetrievedChunk


def test_dataset_loader_validates_required_retrieval_labels(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps({"examples": [{"question": "Q", "expected_document": "a.pdf"}]}))
    assert load_dataset(path)["examples"][0]["expected_document"] == "a.pdf"
    path.write_text(json.dumps({"examples": [{"question": "Q"}]}))
    with pytest.raises(DatasetError):
        load_dataset(path)


def test_retrieval_metrics_use_expected_document_and_rank():
    c1 = Chunk("1", "other.md", 0, "irrelevant", {})
    c2 = Chunk("2", "policy.pdf", 1, "relevant", {"page_number": 5})
    result = retrieval_metrics(
        [RetrievedChunk(c1, .9), RetrievedChunk(c2, .8)], "policy.pdf", expected_page=5
    )
    assert result["mrr"] == .5
    assert result["recall@1"] == 0
    assert result["recall@3"] == 1
    assert result["ndcg@3"] == pytest.approx(1 / __import__("math").log2(3))


def test_token_f1():
    assert token_f1("Tuesday at 6 PM", "Tuesday at 6 PM") == 1.0


class FakeClient:
    settings = None

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def generate(self, prompt, system=None, options=None):
        return GenerationResult("The group meets Tuesday at 6 PM.", .02, 10, 8, True, "fake-model")
        return GenerationResult("The group meets Tuesday at 6 PM [1].", .02, 10, 8, True, "fake-model")


def test_runner_compares_configs_and_persists_run(tmp_path):
    index_path = tmp_path / "index.json"
    index = VectorIndex("fake-embed")
    index.add([Chunk("c1", "sample_policy.md", 0,
                     "The study group meets every Tuesday at 6 PM in Room 204.", {})],
              [[1.0, 0.0]])
    index.save(index_path)
    prompt_path = tmp_path / "prompt.yaml"
    prompt_path.write_text("prompt_id: test\nversion: '1'\nsystem_prompt: Answer from context.\n")
    settings = replace(
        Settings(), embed_model="fake-embed", index_path=index_path,
        prompt_path=prompt_path, top_k=2, vector_top_k=2, bm25_top_k=2,
        min_score=0.0,
    )
    db_path = tmp_path / "runs.db"
    dataset = {"dataset_name": "test", "examples": [{
        "question": "When does the study group meet?",
        "expected_answer": "Tuesday at 6 PM",
        "expected_document": "sample_policy.md",
    }]}
    run = run_evaluation(dataset, settings, FakeClient(),
                         modes=("vector_only", "hybrid"), generate_answers=True,
                         db_path=db_path)
    assert set(run["config_results"]) == {"vector_only", "hybrid"}
    assert run["config_results"]["vector_only"]["metrics"]["recall@5"] == 1
    assert run["config_results"]["vector_only"]["examples"][0]["answer"]
    example = run["config_results"]["vector_only"]["examples"][0]
    assert example["answer"] and example["guardrail_outcome"]["status"] == "passed"
    assert "guardrail_refusal_rate" in run["config_results"]["vector_only"]["metrics"]
    assert get_run(run["run_id"], db_path)["run_id"] == run["run_id"]
    assert len(list_runs(db_path)) == 1
