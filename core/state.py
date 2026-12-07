"""Shared Streamlit session state for the investigation workflow."""
from __future__ import annotations

from typing import Any

import streamlit as st

DEFAULTS: dict[str, Any] = {
    # Module A
    "doc": None,
    "chunks": [],
    "chunk_engine": None,
    "chunk_warnings": [],
    "embedder": None,
    "retriever": None,
    "retrieved": [],
    "retrieval_query": None,
    "all_scores": None,
    "summary": None,
    "verification": None,
    "evaluation": None,
    "benchmark": None,
    # Module C
    "event_meta": None,
    "geocode": None,
    "rainfall_bundle": None,
    "rainfall_findings": [],
    # Module B
    "image_path": None,
    "segmentation": None,
    "references": [],
    "geometry": None,
    "monte_carlo": None,
    "llm_ensemble": {},
    # bookkeeping
    "reports_processed": 0,
    "images_processed": 0,
    "activity": [],
    "last_report_path": None,
}


def init_state() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value() if callable(value) else value


def log_activity(message: str) -> None:
    from datetime import datetime

    st.session_state.activity = (
        [f"{datetime.now():%H:%M:%S} — {message}"] + st.session_state.get("activity", [])
    )[:40]


def reset_module_a() -> None:
    for key in ("doc", "chunks", "chunk_engine", "chunk_warnings", "retriever",
                "retrieved", "all_scores", "summary", "verification", "evaluation",
                "benchmark", "event_meta"):
        st.session_state[key] = DEFAULTS[key]


def reset_module_b() -> None:
    for key in ("image_path", "segmentation", "references", "geometry",
                "monte_carlo", "llm_ensemble"):
        st.session_state[key] = DEFAULTS[key]
