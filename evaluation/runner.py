"""Run repeatable RAG evaluations against a fixed dataset and multiple retrievers."""
import hashlib
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from core.assistant import build_user_prompt, load_prompt
from core.config import Settings
from core.guardrails import assess_retrieval_confidence, build_refusal, validate_answer_sources
from core.wrapper import CappedOllamaClient
from evaluation.metrics import grounding_overlap, overlap_ratio, retrieval_metrics, token_f1
from evaluation.reporting import save_run
from rag.index import VectorIndex
from rag.retrieval import Retriever


def _index_version(path: Path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    except OSError:
        return "unavailable"


def _mean(values):
    values = [value for value in values if value is not None]
    return round(statistics.mean(values), 4) if values else None


def _retriever(index, client, settings, mode: str, rerank_model: str | None = None):
    hybrid = mode != "vector_only"
    rerank = mode == "hybrid_reranked"
    return Retriever(
        index=index,
        embed_fn=client.embed,
        top_k=settings.top_k,
        min_score=settings.min_score,
        vector_top_k=settings.vector_top_k,
        bm25_top_k=settings.bm25_top_k,
        rerank_enabled=rerank,
        rerank_model=rerank_model or settings.rerank_model,
        rerank_top_n=settings.rerank_top_n,
        hybrid_enabled=hybrid,
        rrf_k=settings.rrf_k,
    )


def run_evaluation(dataset: dict, settings: Settings | None = None, client=None,
                   modes=("vector_only", "hybrid"), generate_answers=True,
                   db_path=None) -> dict:
    settings = settings or Settings.from_env()
    client = client or CappedOllamaClient(settings)
    if not modes or any(mode not in {"vector_only", "hybrid", "hybrid_reranked"} for mode in modes):
        raise ValueError("Choose one or more supported retrieval modes.")
    if "hybrid_reranked" in modes and not settings.rerank_model:
        raise ValueError("A Cross-Encoder model name is required for reranking.")

    index = VectorIndex.load(settings.index_path)
    if index.embed_model != settings.embed_model:
        raise ValueError(
            f"Index embedding model '{index.embed_model}' does not match configured model '{settings.embed_model}'."
        )
    prompt = load_prompt(settings.prompt_path)
    prompt_version = f"{prompt.get('prompt_id', '?')}:v{prompt.get('version', '?')}"
    configs = {}

    for mode in modes:
        retriever = _retriever(index, client, settings, mode)
        examples = []
        retrieval_times, generation_times = [], []
        for number, sample in enumerate(dataset["examples"], start=1):
            record = {
                "question": sample["question"],
                "expected_document": sample["expected_document"],
                "expected_page": sample.get("expected_page"),
                "retrieved": [],
                "error": None,
                "answer": None,
                "guardrail_outcome": None,
                "metrics": {},
            }
            started = time.perf_counter()
            try:
                retrieved = retriever.retrieve(sample["question"])
                retrieval_s = time.perf_counter() - started
                retrieval_times.append(retrieval_s)
                record["retrieved"] = [{
                    "document": item.chunk.source,
                    "chunk_id": item.chunk.id,
                    "score": round(float(item.score), 6),
                    "page_number": (item.chunk.metadata or {}).get("page_number"),
                    "page_end": (item.chunk.metadata or {}).get("page_end"),
                    "excerpt": item.chunk.text[:500],
                } for item in retrieved]
                record["metrics"].update(retrieval_metrics(
                    retrieved, sample["expected_document"], sample.get("expected_page"),
                    all_chunks=index.chunks,
                ))
                record["metrics"]["retrieval_latency_ms"] = round(retrieval_s * 1000, 2)

                if generate_answers:
                    if retrieved:
                        generation = client.generate(
                            build_user_prompt(sample["question"], retrieved),
                            system=prompt["system_prompt"], options={"temperature": 0.2},
                        )
                        record["answer"] = generation.text
                        generation_times.append(generation.latency_s)
                        record["metrics"]["generation_latency_ms"] = round(generation.latency_s * 1000, 2)
                        record["metrics"]["answer_correctness_f1"] = token_f1(
                            sample.get("expected_answer", ""), generation.text
                        )
                        record["metrics"]["answer_relevance_overlap"] = overlap_ratio(
                            sample["question"], generation.text
                        )
                        evidence = "\n".join(item.chunk.text for item in retrieved)
                        record["metrics"]["grounding_overlap_proxy"] = grounding_overlap(
                            generation.text, evidence
                        )
                    else:
                        record["answer"] = ""
                assessment = assess_retrieval_confidence(
                    retrieved, sample["question"], settings.guardrail_min_overlap
                )
                record["guardrail_outcome"] = {
                    "status": "passed" if assessment.sufficient else "refused",
                    "stage": "retrieval_confidence", **assessment.to_dict(),
                }

                if generate_answers:
                    if assessment.sufficient:
                        generation = client.generate(
                            build_user_prompt(sample["question"], retrieved),
                            system=prompt["system_prompt"], options={"temperature": 0.0},
                        )
                        source_validation = validate_answer_sources(generation.text, retrieved)
                        record["guardrail_outcome"] = {
                            "status": "passed" if source_validation.valid else "refused",
                            "stage": "source_validation", "retrieval": assessment.to_dict(),
                            "sources": source_validation.to_dict(),
                        }
                        record["answer"] = generation.text if source_validation.valid else build_refusal(source_validation.reason)
                        generation_times.append(generation.latency_s)
                        record["metrics"]["generation_latency_ms"] = round(generation.latency_s * 1000, 2)
                        record["metrics"]["answer_correctness_f1"] = token_f1(
                            sample.get("expected_answer", ""), record["answer"]
                        )
                        record["metrics"]["answer_relevance_overlap"] = overlap_ratio(
                            sample["question"], record["answer"]
                        )
                        evidence = "\n".join(item.chunk.text for item in retrieved)
                        record["metrics"]["grounding_overlap_proxy"] = grounding_overlap(
                            record["answer"], evidence
                        )
                    else:
                        record["answer"] = build_refusal(assessment.reason)
                        record["metrics"]["answer_correctness_f1"] = None
                        record["metrics"]["answer_relevance_overlap"] = None
                        record["metrics"]["grounding_overlap_proxy"] = None
            except Exception as exc:  # retain the failed question instead of aborting the run
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["metrics"]["retrieval_latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
            examples.append(record)

        keys = ["recall@1", "recall@3", "recall@5", "hit_rate@1", "hit_rate@3",
                "hit_rate@5", "mrr", "ndcg@1", "ndcg@3", "ndcg@5",
                "retrieval_latency_ms", "generation_latency_ms", "answer_correctness_f1",
                "answer_relevance_overlap", "grounding_overlap_proxy"]
        aggregate = {key: _mean([e["metrics"].get(key) for e in examples]) for key in keys}
        aggregate["failure_rate"] = round(sum(bool(e["error"]) for e in examples) / len(examples), 4)
        aggregate["empty_retrieval_rate"] = round(
            sum(not e["retrieved"] and not e["error"] for e in examples) / len(examples), 4
        )
        aggregate["evaluated_questions"] = len(examples)
        aggregate["failed_questions"] = sum(bool(e["error"]) for e in examples)
        aggregate["guardrail_refusal_rate"] = round(
            sum((e.get("guardrail_outcome") or {}).get("status") == "refused" for e in examples) / len(examples), 4
        )
        aggregate["answer_generation_enabled"] = bool(generate_answers)
        configs[mode] = {"metrics": aggregate, "examples": examples}

    run = {
        "run_id": str(uuid.uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_name": dataset.get("dataset_name", "unnamed dataset"),
        "metadata": {
            "model": settings.model,
            "embedding_model": settings.embed_model,
            "prompt_version": prompt_version,
            "index_version": _index_version(settings.index_path),
            "index_path": str(settings.index_path),
            "retrieval_modes": list(modes),
            "retrieval_settings": {
                "top_k": settings.top_k, "vector_top_k": settings.vector_top_k,
                "bm25_top_k": settings.bm25_top_k, "min_score": settings.min_score,
                "rerank_model": settings.rerank_model,
                "rerank_top_n": settings.rerank_top_n, "rrf_k": settings.rrf_k,
                "guardrail_min_overlap": settings.guardrail_min_overlap,
            },
            "answer_generation_enabled": bool(generate_answers),
        },
        "config_results": configs,
    }
    save_run(run, db_path) if db_path is not None else save_run(run)
    return run
