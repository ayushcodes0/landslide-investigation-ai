"""Visual theme: a minimal dark design.

One neutral grey scale, white as the only interface accent, and two data
colours (amber for the landslide scar, blue-grey for the debris) that are used
only in images and charts. No cards, no gradients: structure comes from
spacing, type size and hairline rules.
"""
from __future__ import annotations

import streamlit as st

BG = "#0a0a0a"
SURFACE = "#111111"
TEXT = "#ededed"
BODY = "#a1a1a1"
MUTED = "#6e6e6e"
BORDER = "#262626"
DIVIDER = "#1a1a1a"

SCAR = "#e2a75a"     # amber
DEBRIS = "#7fa6c4"   # blue-grey
WARN = "#e2a75a"
BAD = "#e0796b"

# Kept for modules that import the older names.
ACCENT = SCAR
LEAD = BODY

PLOTLY_SEQUENCE = [SCAR, DEBRIS, BODY, BAD]

FONT_SANS = "'Geist', -apple-system, 'Segoe UI', sans-serif"
FONT_MONO = "'Geist Mono', ui-monospace, 'SF Mono', Menlo, monospace"


def plotly_layout() -> dict:
    axis = {
        "gridcolor": DIVIDER, "zerolinecolor": BORDER, "linecolor": BORDER,
        "tickfont": {"family": FONT_MONO, "size": 11, "color": MUTED},
        "title": {"font": {"family": FONT_SANS, "size": 12, "color": MUTED}},
    }
    return {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"color": BODY, "family": FONT_SANS, "size": 12},
        "title": {"font": {"family": FONT_SANS, "size": 14, "color": TEXT},
                  "x": 0, "xanchor": "left"},
        "margin": {"l": 52, "r": 16, "t": 48, "b": 44},
        "xaxis": axis,
        "yaxis": axis,
        "legend": {"bgcolor": "rgba(0,0,0,0)", "orientation": "h", "y": -0.2,
                   "font": {"size": 11, "color": BODY}},
        "colorway": PLOTLY_SEQUENCE,
        "hoverlabel": {"bgcolor": SURFACE, "bordercolor": BORDER,
                       "font": {"family": FONT_MONO, "size": 12, "color": TEXT}},
    }


CSS = f"""
<style>
:root {{ --bg:{BG}; --text:{TEXT}; --body:{BODY}; --muted:{MUTED}; --border:{BORDER}; }}

.stApp {{ background:{BG}; }}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display:none; }}

/* content column */
.block-container, [data-testid="stMainBlockContainer"] {{
  max-width: 980px; padding-top: 4rem; padding-bottom: 6rem;
}}

/* top bar */
header[data-testid="stHeader"] {{
  background: rgba(10,10,10,.85); backdrop-filter: blur(8px);
  border-bottom: 1px solid {DIVIDER};
}}
header[data-testid="stHeader"] a, header[data-testid="stHeader"] [data-testid*="NavLink"] span {{
  font-size: 14px !important; color: {BODY} !important;
}}
header[data-testid="stHeader"] [aria-current="page"] span,
header[data-testid="stHeader"] a[aria-current="page"] {{ color: {TEXT} !important; }}

/* type */
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.ls-kicker {{ font-family:{FONT_MONO}; font-size:12px; color:{MUTED}; margin:0 0 14px; }}
.ls-title {{ font-size: 34px !important; font-weight: 600 !important; line-height: 1.15 !important;
  color:{TEXT}; margin:0 0 12px !important; padding:0 !important; }}
.ls-lead {{ font-size: 16px; line-height: 1.6; color:{BODY}; max-width: 56ch; margin: 0 0 8px; }}

.ls-section {{ margin-top: 56px; padding-top: 28px; border-top: 1px solid {DIVIDER}; }}
.ls-section h2 {{ font-size: 18px !important; font-weight: 600 !important; margin:0 !important;
  padding:0 !important; color:{TEXT}; display:flex; gap:14px; align-items:baseline; }}
.ls-section h2 .n {{ margin-right:14px; font-family:{FONT_MONO}; font-size:12px; font-weight:400; color:{MUTED}; }}
.ls-section p {{ color:{BODY}; font-size:14px; margin:6px 0 0; }}
.ls-label {{ font-size:13px; color:{MUTED}; margin: 20px 0 8px; }}
.ls-source {{ font-size:12.5px; color:{MUTED}; margin: 4px 0 12px; }}
.ls-source b {{ color:{BODY}; font-weight:500; }}

/* inline figures: value over label, no boxes */
.ls-stats {{ display:flex; flex-wrap:wrap; gap: 12px 48px; margin: 20px 0 8px; }}
.ls-stats .v {{ font-size: 24px; font-weight: 500; color:{TEXT}; line-height:1.2;
  font-variant-numeric: tabular-nums; }}
.ls-stats .v.warn {{ color:{WARN}; }}
.ls-stats .l {{ font-size: 12.5px; color:{MUTED}; margin-top:4px; }}

/* plain table */
table.ls-table {{ width:100%; border-collapse:collapse; font-size:14px; margin: 8px 0; }}
table.ls-table th {{ text-align:left; font-weight:400; color:{MUTED}; font-size:12.5px;
  padding: 0 16px 10px 0; border-bottom:1px solid {BORDER}; }}
table.ls-table td {{ padding: 11px 16px 11px 0; border-bottom:1px solid {DIVIDER}; color:{TEXT};
  vertical-align: top; }}
table.ls-table td.mono {{ font-family:{FONT_MONO}; font-size:13px; color:{BODY}; }}
[data-testid="stMarkdownContainer"] table.ls-table th,
[data-testid="stMarkdownContainer"] table.ls-table td {{ background: transparent; border-left:0; border-right:0; border-top:0; }}

/* home step list */
.ls-steps {{ margin-top: 40px; border-top:1px solid {DIVIDER}; }}
[class*="st-key-step_"] {{ border-bottom:1px solid {DIVIDER}; }}
[data-testid="stPageLink"] a {{ justify-content:flex-end; background:transparent; }}
[data-testid="stPageLink"] a span, [data-testid="stPageLink"] p {{ color:{BODY} !important; font-size:14px; }}
[data-testid="stPageLink"] a:hover span, [data-testid="stPageLink"] a:hover p {{ color:{TEXT} !important; }}
.ls-step {{ display:grid; grid-template-columns: 48px 1fr; padding: 22px 0;
}}
.ls-step .n {{ font-family:{FONT_MONO}; font-size:12px; color:{MUTED}; padding-top:3px; }}
.ls-step .t {{ font-size:16px; font-weight:500; color:{TEXT}; }}
.ls-step .d {{ font-size:14px; color:{BODY}; margin-top:4px; }}
.ls-foot {{ margin-top: 40px; font-size: 12.5px; color:{MUTED}; line-height:1.6; }}

.ls-empty {{ color:{MUTED}; font-size:14px; padding: 18px 0; }}
.ls-formula {{ font-family:{FONT_MONO}; font-size:13px; color:{BODY}; margin: 12px 0 4px; }}

/* buttons */
.stButton button, .stDownloadButton button {{ border-radius:6px; font-weight:500; font-size:14px;
  padding: 6px 16px; min-height: 36px; box-shadow:none; }}
[data-testid="stBaseButton-primary"] {{ background:{TEXT}; color:{BG}; border:1px solid {TEXT}; }}
[data-testid="stBaseButton-primary"]:hover {{ background:#ffffff; border-color:#ffffff; color:{BG}; }}
[data-testid="stBaseButton-secondary"] {{ background:transparent; color:{TEXT}; border:1px solid {BORDER}; }}
[data-testid="stBaseButton-secondary"]:hover {{ border-color:#3a3a3a; color:#fff; background:{SURFACE}; }}

/* widgets */
[data-testid="stWidgetLabel"] p {{ font-size:13px !important; color:{BODY} !important; }}
[data-testid="stFileUploaderDropzone"] {{ background:transparent; border:1px dashed {BORDER}; }}
[data-testid="stExpander"] details {{ border:0; border-top:1px solid {DIVIDER}; border-radius:0; }}
[data-testid="stExpander"] summary {{ padding-left:0; font-size:14px; color:{BODY}; }}
[data-testid="stExpander"] summary:hover {{ color:{TEXT}; }}
[role="tablist"] {{ gap: 24px; border-bottom:1px solid {DIVIDER}; }}
[data-testid="stTab"] {{ padding: 8px 0; font-size:14px; color:{MUTED}; }}
[data-testid="stTab"][aria-selected="true"] {{ color:{TEXT}; }}
[data-testid="stAlertContainer"] {{ background:transparent; border:1px solid {BORDER}; border-radius:6px; }}
[data-testid="stAlertContainer"] p {{ font-size:14px; color:{BODY}; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color:{MUTED}; font-size:12.5px; }}
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {{ border:1px solid {DIVIDER}; border-radius:6px; }}
[data-testid="stImage"] img {{ border-radius:4px; }}
[data-testid="stImageCaption"] {{ color:{MUTED}; font-size:12.5px; }}
[data-testid="stStatusWidget"] {{ color:{MUTED}; }}
[data-testid="stProgress"] > div > div > div {{ background:{TEXT}; }}

/* generated summary: keep its headings at body scale */
[class*="st-key-summary_doc"] h1 {{ font-size: 20px !important; }}
[class*="st-key-summary_doc"] h2 {{ font-size: 15px !important; margin-top: 24px !important; }}
[class*="st-key-summary_doc"] h3, [class*="st-key-summary_doc"] h4 {{ font-size: 14px !important; color:{BODY}; }}
[class*="st-key-summary_doc"] p, [class*="st-key-summary_doc"] li {{ font-size:14px; color:{BODY}; line-height:1.65; }}

@media (max-width: 760px) {{
  .ls-title {{ font-size: 28px !important; }}
  .ls-stats {{ gap: 12px 28px; }}
}}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)

