"""Step 4 · Report: everything in one PDF."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import streamlit as st

from config.settings import OUTPUTS_DIR, get_settings
from core.report_generator import ReportBundle, build_report
from core.state import log_activity
from core.yolo_segmentation import model_status, render_overlay
from ui.components import empty, page_header, section, stats


def _overlay_png() -> bytes | None:
    seg = st.session_state.get("segmentation")
    if seg is None:
        return None
    import io

    from PIL import Image

    arr = render_overlay(seg)
    img = Image.fromarray(arr)
    img.thumbnail((1400, 1400))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_bundle() -> ReportBundle:
    settings = get_settings()
    doc = st.session_state.get("doc")
    chunks = st.session_state.get("chunks") or []
    summary = st.session_state.get("summary")
    seg = st.session_state.get("segmentation")
    embedder = st.session_state.get("embedder")

    bundle = ReportBundle(
        title="Landslide Investigation Report",
        mode_label=settings.mode_label,
        document_name=doc.filename if doc else None,
        document_pages=doc.page_count if doc else None,
        parser_used=doc.parser if doc else None,
        chunk_count=len(chunks) or None,
        chunk_engine=st.session_state.get("chunk_engine"),
        witness_count=len({c.witness_number for c in chunks}) if chunks else None,
        embedding_info=(embedder.info().model if embedder else None),
        retrieval_query=st.session_state.get("retrieval_query"),
        top_k=len(st.session_state.get("retrieved") or []) or None,
        retrieved=st.session_state.get("retrieved") or [],
        summary_markdown=summary.markdown if summary else None,
        summary_engine=summary.engine if summary else None,
        summary_model=summary.model if summary else None,
        reflection_applied=bool(summary.reflection_applied) if summary else False,
        verification=st.session_state.get("verification"),
        evaluation=st.session_state.get("evaluation"),
        event_location=st.session_state.get("rain_location"),
        event_date=st.session_state.get("rain_date")
        or (summary.event_date if summary else None),
        geocode=st.session_state.get("geocode"),
        rainfall_bundle=st.session_state.get("rainfall_bundle"),
        rainfall_findings=st.session_state.get("rainfall_findings") or [],
        image_path=st.session_state.get("image_path"),
        segmentation=seg,
        model_status_detail=model_status(settings).detail if seg else None,
        references=st.session_state.get("references") or [],
        geometry=st.session_state.get("geometry"),
        monte_carlo=st.session_state.get("monte_carlo"),
    )
    if seg is not None:
        bundle.overlay_png = _overlay_png()
    return bundle


def render() -> None:
    ss = st.session_state
    page_header("Step 4 of 4", "Report", "All findings from this session in one PDF.")

    checks = [
        ("Witness timeline", ss.get("summary") is not None),
        ("Photograph measured", ss.get("geometry") is not None),
        ("Volume range", ss.get("monte_carlo") is not None),
        ("Rainfall", ss.get("rainfall_bundle") is not None),
    ]
    section(1, "What goes in")
    for name, ok in checks:
        st.markdown(f"{'✓' if ok else '○'}&nbsp;&nbsp;{name}" if ok
                    else f"<span style='color:#6e6e6e'>○&nbsp;&nbsp;{name}</span>",
                    unsafe_allow_html=True)
    if not any(ok for _, ok in checks):
        empty("Run at least one step first.")
        return

    items = []
    v, geom, mc = ss.get("verification"), ss.get("geometry"), ss.get("monte_carlo")
    if v is not None:
        items.append((f"{v.supported}/{v.total_claims}", "timeline lines backed"))
    if geom is not None:
        items.append((f"{geom.debris_volume_m3:,.0f} m³", "debris volume"))
    if mc is not None:
        lo, hi = mc.debris_volume.ci(mc.ci_level)
        items.append((f"{lo:,.0f} – {hi:,.0f} m³", "90% range"))
    if items:
        stats(items)

    section(2, "Download")
    if st.button("Create PDF", type="primary"):
        out = OUTPUTS_DIR / f"landslide_investigation_report_{datetime.now():%Y%m%d_%H%M%S}.pdf"
        with st.spinner("Creating"):
            ss.last_report_path = str(build_report(_build_bundle(), out))
        log_activity("Generated report")
    last = ss.get("last_report_path")
    if last and Path(last).exists():
        st.download_button("Download PDF", Path(last).read_bytes(),
                           file_name=Path(last).name, mime="application/pdf")
