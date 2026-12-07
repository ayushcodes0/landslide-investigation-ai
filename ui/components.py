"""Small UI helpers shared by every page.

Pages are built from five things only: a page header, numbered sections,
inline figures, plain tables and a one-line source note.
"""
from __future__ import annotations

import html
from typing import Sequence

import streamlit as st

from ui.theme import plotly_layout

#: Plain-language names for where a result came from.
SOURCE_LABELS = {
    "model": "fine-tuned YOLOv8n-Seg model",
    "llm": "language model",
    "deterministic": "local rule-based algorithm (no LLM)",
    "coco-prior": "COCO detection with a standard size prior",
    "manual": "manual input",
    "parametric": "parametric sampling of the stated ranges (no LLM ensemble)",
    "ensemble": "resampled LLM responses",
    "csv": "CSV rainfall data",
    "open-meteo-era5": "Open-Meteo ERA5 reanalysis",
    "unavailable": "not available",
}


def _html(markup: str) -> None:
    """Render HTML without Markdown turning indented lines into code blocks."""
    compact = "".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def esc(value) -> str:
    return html.escape(str(value))


def page_header(kicker: str, title: str, lead: str = "") -> None:
    _html(f'<div class="ls-kicker">{esc(kicker)}</div>'
          f'<h1 class="ls-title">{esc(title)}</h1>'
          + (f'<p class="ls-lead">{esc(lead)}</p>' if lead else ""))


def section(number: int | str, title: str, sub: str = "") -> None:
    _html(f'<div class="ls-section"><h2><span class="n">{esc(str(number).zfill(2))}</span>'
          f'&nbsp;&nbsp;&nbsp;{esc(title)}</h2>' + (f'<p>{esc(sub)}</p>' if sub else "") + "</div>")


def label(text: str) -> None:
    _html(f'<div class="ls-label">{esc(text)}</div>')


def source(kind: str, detail: str = "") -> None:
    """One muted line naming the engine that produced the result."""
    name = SOURCE_LABELS.get(kind, kind)
    extra = f" · {esc(detail)}" if detail else ""
    _html(f'<div class="ls-source">Source: <b>{esc(name)}</b>{extra}</div>')


def stats(items: Sequence[tuple]) -> None:
    """Inline figures. items: (value, label) or (value, label, "warn")."""
    cells = ""
    for item in items:
        value, text = item[0], item[1]
        tone = item[2] if len(item) > 2 else ""
        cells += (f'<div><div class="v {esc(tone)}">{esc(value)}</div>'
                  f'<div class="l">{esc(text)}</div></div>')
    _html(f'<div class="ls-stats">{cells}</div>')


def table(headers: Sequence[str], rows: Sequence[Sequence], *, mono: Sequence[int] = ()) -> None:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(
            f'<td class="{"mono" if i in mono else ""}">{esc(c)}</td>' for i, c in enumerate(r)
        ) + "</tr>"
        for r in rows
    )
    _html(f'<table class="ls-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>')


def empty(text: str) -> None:
    _html(f'<div class="ls-empty">{esc(text)}</div>')


def formula(text: str) -> None:
    """``text`` is trusted HTML written in the page modules."""
    _html(f'<div class="ls-formula">{text}</div>')


def styled_plot(fig, *, height: int | None = None, key: str | None = None) -> None:
    fig.update_layout(**plotly_layout())
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, use_container_width=True, key=key)
