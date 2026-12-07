"""Step 1 · Witness reports: a cited, verified timeline."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import SAMPLE_REPORTS_DIR, get_settings
from core.document_processor import parse_any
from core.embeddings import build_embedder
from core.evaluation import evaluate_summary
from core.llm_client import get_llm_client
from core.retriever import EmbeddingRetriever
from core.semantic_chunker import build_chunks
from core.source_attribution import strip_unsupported, verify_summary
from core.state import log_activity, reset_module_a
from core.summarizer import DEFAULT_QUERY, format_evidence_block, generate_summary
from ui.components import empty, label, page_header, section, source, stats, table

QUESTIONS = [
    DEFAULT_QUERY,
    "What happened before the landslide?",
    "Were there any warning signs?",
    "Was water seepage reported?",
    "What damage was reported?",
]


def _samples() -> list[Path]:
    files = [p for p in SAMPLE_REPORTS_DIR.glob("*")
             if p.suffix.lower() in {".pdf", ".txt"} and "REFERENCE" not in p.name]
    return sorted(files, key=lambda p: ("SCANNED" in p.name.upper(), p.name))


def _ingest(path: Path) -> None:
    settings = get_settings()
    client = get_llm_client()
    reset_module_a()
    with st.spinner("Reading the report"):
        doc = parse_any(path, enable_ocr=True)
        chunks, engine, warns = build_chunks(doc, client)
        embedder = build_embedder(settings)
        st.session_state.update(
            doc=doc, chunks=chunks, chunk_engine=engine, chunk_warnings=warns,
            embedder=embedder, retriever=EmbeddingRetriever(chunks, embedder))
        st.session_state.reports_processed += 1
    log_activity(f"Ingested {path.name}: {len(chunks)} chunks")


def render() -> None:
    page_header("Step 1 of 4", "Witness reports",
                "Load a report, ask a question, get a timeline where every line names its source.")

    section(1, "Load a report")
    left, right = st.columns(2, gap="large")
    with left:
        up = st.file_uploader("Witness report (PDF or text)", type=["pdf", "txt"])
        if up is not None and st.button("Read upload", type="primary"):
            tmp = Path(tempfile.gettempdir()) / f"lsai_{up.name}"
            tmp.write_bytes(up.getbuffer())
            _ingest(tmp)
    with right:
        pick = st.selectbox("Or a sample report", _samples(), format_func=lambda p: p.name)
        if st.button("Use sample"):
            _ingest(pick)
        st.caption("Samples are reconstructions written for this project.")

    doc = st.session_state.get("doc")
    chunks = st.session_state.get("chunks") or []
    if doc is None:
        return
    stats([(doc.page_count, "pages"), (len(chunks), "statements"),
           (len({c.witness_number for c in chunks}), "witnesses")])
    with st.expander("See the statements"):
        st.dataframe(pd.DataFrame([{
            "Witness": c.witness_number, "Page": c.page_number, "Statement": c.statement,
        } for c in chunks]), use_container_width=True, hide_index=True, height=300)

    section(2, "Ask a question")
    col_q, col_k = st.columns([4, 1])
    query = col_q.selectbox("Question", QUESTIONS)
    top_k = col_k.number_input("Top K", 1, max(len(chunks), 1),
                               min(get_settings().top_k, len(chunks)))
    if st.button("Find statements", type="primary"):
        st.session_state.retrieved = st.session_state.retriever.retrieve(query, top_k=int(top_k))
        st.session_state.retrieval_query = query
        st.session_state.summary = st.session_state.verification = None
        st.session_state.evaluation = None
        log_activity(f"Retrieved Top-{int(top_k)} for: {query[:48]}")
    results = st.session_state.get("retrieved") or []
    if not results:
        return
    with st.expander(f"{len(results)} closest statements"):
        st.dataframe(pd.DataFrame([r.to_row() for r in results]),
                     use_container_width=True, hide_index=True)

    section(3, "Timeline")
    client = get_llm_client()
    if st.button("Write timeline", type="primary"):
        with st.spinner("Writing"):
            summary = generate_summary(results, client, st.session_state.retrieval_query,
                                       reflect=client.available)
            st.session_state.summary = summary
            st.session_state.verification = verify_summary(
                summary, embedder=st.session_state.embedder)
        log_activity(f"Generated summary ({summary.engine} engine)")
    summary = st.session_state.get("summary")
    if summary is None:
        return
    v = st.session_state.get("verification")
    source(summary.engine)
    stats([(f"{v.supported}/{v.total_claims}", "lines backed by their source"),
           (f"{v.support_rate:.0%}", "support rate")] if v else [])
    text = strip_unsupported(summary, v) if v and v.flagged else summary.markdown
    st.container(key="summary_doc").markdown(text)

    with st.expander("Score the timeline (ROUGE, BERTScore)"):
        ref = SAMPLE_REPORTS_DIR / "KwunLungLau_1994_REFERENCE_SUMMARY.txt"
        if st.button("Score"):
            settings = get_settings()
            with st.spinner("Scoring"):
                st.session_state.evaluation = evaluate_summary(
                    summary.markdown,
                    reference=ref.read_text(encoding="utf-8") if ref.exists() else None,
                    source_statements=format_evidence_block(results), client=client,
                    bertscore_model=settings.bertscore_model,
                    enable_bertscore=settings.enable_bertscore)
        ev = st.session_state.get("evaluation")
        if ev is None:
            empty("Compared against a reference summary written from the public record.")
        else:
            metrics = list(ev.rouge) + ([ev.bertscore] if ev.bertscore else [])
            table(["Metric", "Score"], [
                [m.name, f"{m.value:.4f}" if m.available and m.value is not None else "—"]
                for m in metrics], mono=(1,))
            label("LLM judge")
            st.caption(f"Mean {ev.judge_mean:.2f} / 5" if ev.judge_available else ev.judge_detail)
