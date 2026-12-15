"""Feature 9: Streamlit evaluation dashboard for repeatable RAG benchmarks."""
import json
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import Settings
from core.wrapper import CappedOllamaClient
from evaluation.dataset import DatasetError, load_dataset
from evaluation.reporting import get_run, list_runs
from evaluation.runner import run_evaluation

st.title("RAG Evaluation Dashboard")
st.caption("Benchmark retrieval configurations against the same fixed dataset and review quality, grounding, latency, and failures.")

DATASET_DIR = ROOT / "evaluation" / "datasets"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

with st.sidebar:
    st.header("Evaluation setup")
    dataset_files = sorted(DATASET_DIR.glob("*.json"))
    dataset_names = [path.name for path in dataset_files]
    if dataset_names:
        selected_name = st.selectbox("Evaluation dataset", dataset_names)
    else:
        selected_name = None
        st.info("Upload a JSON evaluation dataset to get started.")

    uploaded = st.file_uploader("Add dataset (.json)", type=["json"])
    if uploaded is not None:
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(uploaded.name).name)
        if not safe_name.endswith(".json"):
            safe_name += ".json"
        destination = DATASET_DIR / safe_name
        try:
            payload = json.loads(uploaded.getvalue().decode("utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("examples"), list):
                raise ValueError("Expected a JSON object containing an 'examples' list.")
            destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            st.success(f"Saved {safe_name}. Refresh the page to select it.")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            st.error(f"Invalid dataset: {exc}")

    st.divider()
    include_reranking = st.checkbox("Include hybrid + Cross-Encoder", value=False)
    generate_answers = st.checkbox(
        "Generate answers (quality/grounding metrics)", value=False,
        help="Calls the configured local Ollama model for every question and retrieval configuration. This can take time and is subject to the Ollama rate limit.",
    )
    st.caption("Vector-only and hybrid retrieval are always compared. Cross-Encoder reranking is optional.")

settings = Settings.from_env()
selected_dataset = None
if selected_name:
    try:
        selected_dataset = load_dataset(DATASET_DIR / selected_name)
    except DatasetError as exc:
        st.error(str(exc))

if selected_dataset:
    st.subheader(selected_dataset["dataset_name"])
    st.caption(f"{len(selected_dataset['examples'])} evaluation questions")
    preview = pd.DataFrame(selected_dataset["examples"])
    st.dataframe(preview, use_container_width=True, hide_index=True)

    if not settings.index_path.is_file():
        st.warning(f"Vector index not found at `{settings.index_path}`. Build it first with `python -m scripts.ingest`.")
    else:
        if st.button("Run evaluation", type="primary", use_container_width=True):
            modes = ["vector_only", "hybrid"]
            if include_reranking:
                modes.append("hybrid_reranked")
            try:
                with st.spinner("Running the same evaluation dataset against each retrieval configuration..."):
                    result = run_evaluation(
                        selected_dataset,
                        settings=settings,
                        client=CappedOllamaClient(settings),
                        modes=tuple(modes),
                        generate_answers=generate_answers,
                    )
                st.session_state["latest_evaluation_run"] = result["run_id"]
                st.success(f"Evaluation completed. Run ID: {result['run_id']}")
            except Exception as exc:
                st.error(f"Evaluation could not be completed: {type(exc).__name__}: {exc}")

st.divider()
st.header("Evaluation results")

runs = list_runs(limit=50)
latest_id = st.session_state.get("latest_evaluation_run")
run_ids = [run["run_id"] for run in runs]
if run_ids:
    default_index = run_ids.index(latest_id) if latest_id in run_ids else 0
    selected_run_id = st.selectbox("Saved evaluation run", run_ids, index=default_index,
                                   format_func=lambda rid: next(
                                       f"{r['created_at']} · {r['dataset_name']} · {rid[:8]}"
                                       for r in runs if r["run_id"] == rid
                                   ))
    selected_run = get_run(selected_run_id)
    st.caption(f"Created: {selected_run['created_at']} · Dataset: {selected_run['dataset_name']}")
    metadata = selected_run["metadata"]
    with st.expander("Run reproducibility details"):
        st.json(metadata)

    summary_rows = []
    for mode, payload in selected_run["config_results"].items():
        summary_rows.append({"Configuration": mode, **payload["metrics"]})
    summary = pd.DataFrame(summary_rows).set_index("Configuration")
    st.subheader("Configuration comparison")
    st.dataframe(summary, use_container_width=True)

    chart_columns = [column for column in ("recall@5", "mrr", "ndcg@5", "retrieval_latency_ms")
                     if column in summary.columns and summary[column].notna().any()]
    if chart_columns:
        st.bar_chart(summary[chart_columns])

    quality_columns = [column for column in (
        "answer_correctness_f1", "answer_relevance_overlap", "grounding_overlap_proxy"
    ) if column in summary.columns and summary[column].notna().any()]
    if quality_columns:
        st.subheader("Answer quality and grounding indicators")
        st.dataframe(summary[quality_columns], use_container_width=True)
        st.caption("Answer correctness and relevance are lexical-overlap proxies. Grounding overlap is a heuristic token-support proxy, not a semantic faithfulness score. Review examples before drawing conclusions.")
    elif metadata.get("answer_generation_enabled") is False:
        st.info("Answer generation was disabled for this run. Enable it when running an evaluation to calculate answer-quality and grounding proxies.")

    for mode, payload in selected_run["config_results"].items():
        st.subheader(f"{mode} — individual questions")
        examples = payload["examples"]
        failed = [item for item in examples if item.get("error") or item.get("metrics", {}).get("recall@5", 0) == 0]
        if failed:
            st.warning(f"{len(failed)} question(s) had an error or did not retrieve the expected document/page at Recall@5.")
        for item in examples:
            title = item["question"]
            if item.get("error"):
                title = "⚠️ " + title
            elif item.get("metrics", {}).get("recall@5", 0) == 0:
                title = "❌ " + title
            with st.expander(title):
                if item.get("error"):
                    st.error(item["error"])
                st.write("**Expected document:**", item["expected_document"])
                if item.get("expected_page") is not None:
                    st.write("**Expected page:**", item["expected_page"])
                if item.get("answer") is not None:
                    st.write("**Generated answer:**", item["answer"] or "No answer generated (no retrieved context).")
                st.write("**Metrics:**", item.get("metrics", {}))
                if item.get("retrieved"):
                    st.write("**Retrieved evidence:**")
                    for rank, retrieved in enumerate(item["retrieved"], start=1):
                        page = retrieved.get("page_number") or "Unavailable"
                        st.markdown(f"{rank}. `{retrieved['document']}` · page {page} · score {retrieved['score']}")
                        st.caption(retrieved["excerpt"])
                else:
                    st.info("No chunks were retrieved.")
else:
    st.info("No saved evaluation runs yet. Select a dataset and run an evaluation above.")

st.caption("Evaluation runs are stored locally in `data/evaluation/evaluation_runs.db`. The bundled sample dataset is a smoke test; use a reviewed, representative dataset for meaningful quality comparisons.")
