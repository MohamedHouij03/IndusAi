"""Evaluation page: measured results (read from evaluation/results), retrieval and chunk inspection, system state."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from components.api_client import ApiError, get_client
from components.ui import (
    alert, doc_code, dot, empty, esc, evaluation_engine, fmt_score, fmt_time, kv, page_header, panel_label, render,
    score_bar, section, show_api_error, status_tag, system_status, table, tag,
)

api = get_client()
page_header("evaluation", description="Evaluation results, pipeline inspection and configuration.")

try:
    pipeline = api.pipeline()
    documents = api.documents()
    results = {r["name"]: r for r in api.evaluations()}
except ApiError as error:
    show_api_error(error)
    st.stop()

indexed = [d for d in documents if d["status"] == "indexed"]
doc_names = {d["id"]: f'{doc_code(d["id"])}  {d["original_filename"]}' for d in indexed}


def check(value: bool | None) -> str:
    if value is None:
        return '<span class="na">-</span>'
    return tag("pass", "ok") if value else tag("fail", "error")


tab_eval, tab_probe, tab_chunks, tab_system = st.tabs(["Results", "Retrieval", "Chunks", "System"])

# ------------------------------------------------------------------ results
with tab_eval:
    experiments = api.evaluation("rag_experiments") if "rag_experiments" in results else None
    academic = api.evaluation("academic_tests") if "academic_tests" in results else None
    if not experiments and not academic:
        empty("No evaluation result yet", "Run `python scripts/evaluate_rag.py`.", "flask-conical")

    if academic:
        section("Tests T1-T5", None, f'{esc(academic["parsing_mode"])} / {esc(academic["retrieval_mode"])} / '
                                     f'k={academic["top_k"]}')
        fallback_tests = [t["id"] for t in academic["tests"] if t.get("generation") == "extractive_fallback"
                          or (t.get("generation") is None and t.get("engine") == "extractive")]
        if fallback_tests:
            alert(f"{', '.join(fallback_tests)}: answered by the extractive fallback (LLM unreachable during the run).", "warn")
        head = [("Test", "mono"), ("Question", "wide"), ("Status", ""), ("Retrieval", ""), ("Citations", ""),
                ("Answer", ""), ("Best cosine", "num"), ("Latency", "num")]
        body = [[esc(t["id"]), esc(t["question"]), status_tag(t["status"]), check(t["retrieval_hit"]),
                 check(t["citation_correct"]), check(t["answer_correct"]), fmt_score(t["best_similarity"], 4),
                 f'{t["latency_ms"]:.0f} ms'] for t in academic["tests"]]
        render(table(head, body))
        test_id = st.segmented_control("Inspect test", [t["id"] for t in academic["tests"]], key="lab_test")
        if test_id:
            test = next(t for t in academic["tests"] if t["id"] == test_id)
            c1, c2 = st.columns([1.2, 1], gap="large")
            with c1:
                panel_label("Generated answer")
                st.code(test["answer"] or "(empty)", language=None, wrap_lines=True, height=240)
            with c2:
                panel_label("Expected")
                render(kv([("Answer", test["expected_answer"]),
                           ("Sources", ", ".join(f'{s["document"]} p.{s["page"]}' for s in test["expected_sources"])),
                           ("Cited", ", ".join(f'{c["document"]} p.{c["page"]}' for c in test["citations"]) or "none")],
                          text_keys={"Answer"}))

    if experiments:
        engine = evaluation_engine(experiments)
        configs = experiments["configurations"]
        retrieval = experiments["retrieval_metrics"]
        answers = experiments.get("answer_metrics") or {}
        default = "table_aware_hybrid"
        dataset = experiments["dataset"]
        section("Configurations", None, f'{dataset["questions"]} questions ({dataset["answerable"]} answerable / '
                                        f'{dataset["unanswerable"]} unanswerable), run {esc(fmt_time(experiments["generated_at"]))}')
        if engine.startswith("extractive fallback"):
            alert("Part of this run used the extractive fallback (LLM unreachable): answer metrics do not describe the LLM.",
                  "warn")
        head = [("Configuration", ""), ("Hit@1", "num"), ("Recall@3", "num"), ("Recall@5", "num"), ("MRR", "num"),
                ("Latency", "num"), ("Answer acc.", "num"), ("Abstention", "num"), ("Citation prec.", "num")]
        body = []
        for k in configs:
            r, a = retrieval.get(k, {}), answers.get(k, {})
            name = esc(configs[k]["label"].replace(" (IndusAI default)", "")) + (" (default)" if k == default else "")
            body.append([name, fmt_score(r.get("hit@1")), fmt_score(r.get("recall@3")), fmt_score(r.get("recall@5")),
                         fmt_score(r.get("mrr")), f'{r.get("mean_latency_ms", 0):.0f} ms',
                         fmt_score(a.get("answer_accuracy")), fmt_score(a.get("abstention_accuracy")),
                         fmt_score(a.get("citation_precision"))])
        render(table(head, body))
        with st.expander("Metric definitions"):
            render(kv(experiments["metric_definitions"].items(), text_keys=experiments["metric_definitions"].keys()))
        with st.expander(f"Per-question results ({len(experiments['per_question'])} rows)"):
            frame = pd.DataFrame(experiments["per_question"]).drop(columns=["answer"], errors="ignore")
            st.dataframe(frame, hide_index=True, width="stretch", height=360)

# ------------------------------------------------------------------ retrieval
with tab_probe:
    q1, q2, q3, q4 = st.columns([4, 1.1, 1.2, 0.9], vertical_alignment="bottom")
    query = q1.text_input("Query", value="What is the maximum drain-source voltage of the STP40NF10?", key="probe_query")
    top_k = q2.number_input("Top-k", 1, 20, 5, key="probe_k")
    mode = q3.selectbox("Method", ["hybrid", "semantic", "keyword"], key="probe_mode")
    if q4.button("Retrieve", type="primary", width="stretch") and query.strip():
        try:
            st.session_state["probe"] = api.search(query, int(top_k), mode)
        except ApiError as error:
            show_api_error(error)
    result = st.session_state.get("probe")
    if result:
        left, right = st.columns([1.1, 1], gap="large")
        with left:
            section("Ranking", None, f'{len(result["hits"])} chunks / {result["latency_ms"]:.0f} ms')
            render(table([("Rank", "num"), ("Chunk", "mono"), ("Page", "num"), ("Cosine", ""), ("BM25", "num"),
                          ("RRF", "num")],
                         [[str(h["rank"]), esc(h["chunk_id"]), str(h["page"]), score_bar(h["semantic_score"]),
                           fmt_score(h["keyword_score"], 2), fmt_score(h["fused_score"], 4)] for h in result["hits"]]))
        with right:
            section("Chunk text")
            pick = st.selectbox("Chunk", [h["rank"] for h in result["hits"]], key="probe_pick",
                                format_func=lambda r: next(f'#{r}  {h["chunk_id"]}  p.{h["page"]}'
                                                           for h in result["hits"] if h["rank"] == r))
            hit = next(h for h in result["hits"] if h["rank"] == pick)
            st.code(hit["text"], language=None, wrap_lines=True, height=380)

# ------------------------------------------------------------------ chunks
with tab_chunks:
    if not indexed:
        empty("No indexed document")
    else:
        doc_id = st.selectbox("Document", list(doc_names), format_func=doc_names.get, key="chunk_doc")
        try:
            chunks = api.document_chunks(doc_id)
        except ApiError as error:
            show_api_error(error)
            st.stop()
        left, right = st.columns([1, 1.2], gap="large")
        with left:
            frame = pd.DataFrame([{"Chunk": c["chunk_id"], "Page": c["page"], "Chars": c["char_count"],
                                   "Table": c["contains_table"]} for c in chunks])
            selection = st.dataframe(frame, hide_index=True, width="stretch", height=420, on_select="rerun",
                                     selection_mode="single-row", key="chunk_table")
        with right:
            rows = selection.selection.rows if selection and selection.selection else []
            chunk = chunks[rows[0]] if rows else (chunks[0] if chunks else None)
            if chunk:
                section(chunk["chunk_id"], None, f'page {chunk["page"]} / {chunk["char_count"]} chars')
                st.code(chunk["text"], language=None, wrap_lines=True, height=260)
                with st.expander("Metadata"):
                    st.code(json.dumps(chunk["metadata"], indent=2, ensure_ascii=False), language="json")

# ------------------------------------------------------------------ system
with tab_system:
    try:
        health = api.health(check_llm=True)
    except ApiError as error:
        show_api_error(error)
        st.stop()
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        section("Health")
        rows = []
        for name, item in health["checks"].items():
            tone = "ok" if item["ok"] else ("warn" if name in ("llm", "academic_corpus") else "error")
            label = "corpus" if name == "academic_corpus" else name.replace("_", " ")
            rows.append([f'{dot(tone)}{esc(label)}', esc(item["detail"])])
        render(table([("Component", "nowrap"), ("Detail", "detail")], rows))
        if st.button("Re-run checks"):
            system_status.clear()
            st.rerun()

        section("Documents")
        vectors = pipeline.get("vectors_by_document", {})
        render(table([("File", "mono"), ("Pages", "num"), ("Chunks", "num"), ("Vectors", "num"), ("Status", "")],
                     [[esc(d["original_filename"]), str(d["page_count"] or "-"), str(d["chunk_count"]),
                       str(vectors.get(str(d["id"]), 0)), status_tag(d["status"])] for d in documents]))
    with right:
        section("Configuration")
        render(kv([
            ("PARSING_MODE", pipeline["parsing_mode"]),
            ("CHUNK_SIZE / CHUNK_OVERLAP", f'{pipeline["chunk_size"]} / {pipeline["chunk_overlap"]}'),
            ("EMBEDDING_MODEL", f'{pipeline["embedding_model"]} ({pipeline["embedding_dimension"]}d)'),
            ("Vector store", f'{pipeline["vector_store"]} / {pipeline["collection"]}'),
            ("RETRIEVAL_MODE", pipeline["retrieval_mode"]),
            ("RAG_TOP_K", pipeline["top_k"]),
            ("RAG_MIN_SCORE", pipeline["min_similarity"]),
            ("RAG_HISTORY_TURNS", pipeline["history_turns"]),
            ("LLM", f'{pipeline["llm_provider"]} / {pipeline["llm_model"] or "none"}'),
            ("LLM_TEMPERATURE", pipeline["llm_temperature"]),
        ]))
