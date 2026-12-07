"""Home: the four steps of an investigation."""
from __future__ import annotations

import streamlit as st

from core.llm_client import get_llm_client
from ui import nav
from ui.components import _html, esc, page_header

STEPS = [
    ("witness", "Witness reports", "Turn what witnesses said into a timeline with sources.",
     "summary"),
    ("image", "Site photograph", "Measure the scar and estimate the debris volume.", "geometry"),
    ("rainfall", "Rainfall", "See how much it rained around the event date.", "rainfall_bundle"),
    ("report", "Report", "Download all findings as one PDF.", "last_report_path"),
]


def render() -> None:
    page_header(
        "Urban landslide investigation",
        "What happened, and how big was it?",
        "Four steps take you from raw evidence to a report an engineer can check.",
    )
    st.markdown('<div class="ls-steps"></div>', unsafe_allow_html=True)
    for i, (key, title, text, flag) in enumerate(STEPS, start=1):
        row = st.container(key=f"step_{key}")
        left, right = row.columns([5, 1], vertical_alignment="center")
        with left:
            _html(f'<div class="ls-step"><div class="n">{i:02d}</div>'
                  f'<div><div class="t">{esc(title)}</div><div class="d">{esc(text)}</div></div></div>')
        with right:
            done = bool(st.session_state.get(flag))
            st.page_link(nav.PAGES[key], label="Done ✓" if done else "Start →")

    mode = ("API mode" if get_llm_client().available
            else "Local mode · no API key, language-model steps use local algorithms")
    _html(f'<div class="ls-foot">{esc(mode)}<br>Method: Pang et al. (2026), '
          '<i>Soils and Foundations</i> 66, 101789.</div>')
