# Feature 9 — Evaluation Dashboard

The dashboard is available as a Streamlit multipage view when the integrated UI is launched with:

```bash
streamlit run "basic ui/app.py"
```

## Dataset format

Datasets are JSON objects with a `dataset_name` and an `examples` array. Every example requires a `question` and `expected_document`. `expected_answer` is used for answer-quality checks; `expected_page` optionally makes document matching page-aware. See `evaluation/datasets/dataset_template.json`.

## Compared configurations

- `vector_only`: existing cosine-similarity retrieval.
- `hybrid`: vector retrieval + BM25 + Reciprocal Rank Fusion.
- `hybrid_reranked`: hybrid retrieval followed by the configured Sentence Transformers CrossEncoder (optional; model may need to be downloaded locally).

Each selected configuration runs against the same loaded index and evaluation examples. The dashboard records retrieval settings, model, embedding model, prompt version, index-file SHA-256 prefix, timestamp, and run ID.

## Metrics

Retrieval metrics are calculated from the expected document/page labels: Recall@1/3/5, Hit Rate@1/3/5, MRR, and nDCG@1/3/5. Retrieval latency, generation latency, failure rate, and empty-retrieval rate are also recorded.

When answer generation is enabled, answer correctness uses token F1, answer relevance uses question/answer token overlap, and grounding uses an answer/evidence token-overlap proxy. These are inexpensive lexical indicators, **not semantic faithfulness judgments**. A human review or separately validated judge is needed before claiming that an answer is faithful or factually correct.

## Persistence and limitations

Runs and per-question examples are saved in `data/evaluation/evaluation_runs.db` (local SQLite; ignored by Git). The bundled sample dataset is only a smoke test. For meaningful comparisons, curate a fixed dataset with representative questions, verified reference answers, and correct source labels. Keep the dataset identical across runs and inspect failed examples before concluding that one retrieval configuration is better.

Answer generation makes one local Ollama call per question per selected configuration and is subject to the configured rate limit. Retrieval-only runs do not call the generation model.
