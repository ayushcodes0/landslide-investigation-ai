"""Step 3 · Rainfall around the event date."""
from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import SAMPLE_RAINFALL_DIR, get_settings
from core.llm_client import get_llm_client
from core.rainfall_analyzer import (
    antecedent_totals,
    build_date_window,
    extract_event_metadata,
    fetch_open_meteo,
    geocode,
    load_rainfall_csv,
    summarise_rainfall,
)
from core.state import log_activity
from ui.components import page_header, section, source, stats, styled_plot
from ui.theme import BAD, DEBRIS


def _use(bundle, note: str) -> None:
    st.session_state.rainfall_bundle = bundle
    st.session_state.rainfall_findings = summarise_rainfall(bundle, st.session_state["rain_date"])
    log_activity(note)


def render() -> None:
    page_header("Step 3 of 4", "Rainfall",
                "How much did it rain in the days around the landslide?")

    section(1, "Where and when")
    summary = st.session_state.get("summary")
    if summary is not None and st.button("Read from the witness timeline"):
        st.session_state.event_meta = extract_event_metadata(summary.markdown, get_llm_client())
    meta = st.session_state.get("event_meta")
    col_a, col_b = st.columns([2, 1])
    location = col_a.text_input(
        "Location", meta.location if meta and meta.location else "Kwun Lung Lau, Hong Kong")
    event_date = col_b.date_input(
        "Date", meta.event_date if meta and meta.event_date else date(1994, 7, 23),
        min_value=date(1940, 1, 1), max_value=date.today())
    st.session_state["rain_location"], st.session_state["rain_date"] = location, event_date

    section(2, "Get rainfall")
    tab_sample, tab_api, tab_csv = st.tabs(["Sample", "Live ERA5", "Upload CSV"])
    with tab_sample:
        samples = sorted(SAMPLE_RAINFALL_DIR.glob("*.csv"))
        pick = st.selectbox("Sample", samples, format_func=lambda p: p.name)
        if st.button("Use sample"):
            _use(load_rainfall_csv(pick, source_label=f"bundled ERA5 sample '{pick.name}'"),
                 f"Loaded sample rainfall {pick.name}")
    with tab_api:
        if st.button("Find location and fetch"):
            try:
                with st.spinner("Fetching"):
                    g = geocode(location)
                    st.session_state.geocode = g
                    start, end = build_date_window(event_date, get_settings().rainfall_window_days)
                    bundle = fetch_open_meteo(g.latitude, g.longitude, start, end,
                                              n_points=get_settings().n_rainfall_points)
                if bundle.available:
                    _use(bundle, "Retrieved ERA5 rainfall")
                else:
                    st.error(bundle.detail)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not fetch rainfall: {exc}")
        st.caption("OpenStreetMap for the location, Open-Meteo ERA5 for rainfall.")
    with tab_csv:
        up = st.file_uploader("CSV with date and rainfall_mm", type=["csv"])
        if up is not None and st.button("Load CSV"):
            _use(load_rainfall_csv(up, source_label=f"uploaded file '{up.name}'"),
                 f"Loaded rainfall CSV {up.name}")

    bundle = st.session_state.get("rainfall_bundle")
    if bundle is None or not bundle.available:
        return
    section(3, "Result")
    source(bundle.source)
    s = bundle.series[0]
    peak = s.peak()
    totals = antecedent_totals(s, event_date)
    stats([
        (f"{totals.get('Event day', 0):.1f} mm", "on the day"),
        (f"{totals.get('3-day antecedent (to event day)', 0):.1f} mm", "last 3 days"),
        (f"{peak[1]:.1f} mm" if peak else "—",
         f"wettest day, {peak[0].strftime('%d %b')}" if peak else "wettest day"),
    ])
    fig = go.Figure(go.Bar(x=s.dates, y=s.values_mm, marker_color=DEBRIS))
    fig.add_vline(x=pd.Timestamp(event_date).value // 10**6, line_dash="dot",
                  line_color=BAD, annotation_text="landslide")
    fig.update_layout(title="Daily rainfall", yaxis_title="mm")
    styled_plot(fig, height=300)
    for line in st.session_state.get("rainfall_findings") or []:
        st.caption(line)
