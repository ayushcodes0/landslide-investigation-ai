"""Build the presentation deck from the project's real outputs.

Every figure embedded here is produced by ``scripts.make_demo_assets`` (which
runs the actual pipeline) or is a screenshot of the running application. No
number on a slide is typed by hand that the app did not produce.

    .venv/bin/python -m scripts.make_slides
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

from config.settings import ROOT_DIR

FIG = ROOT_DIR / "assets" / "figures"
SHOT = ROOT_DIR / "assets" / "screenshots"
OUT = ROOT_DIR / "Landslide_Investigation_AI_Presentation.pptx"

# Palette lifted from the application's own stylesheet.
BG = RGBColor(0x0B, 0x11, 0x20)
PANEL = RGBColor(0x13, 0x1C, 0x2E)
TEXT = RGBColor(0xE6, 0xED, 0xF8)
MUTED = RGBColor(0x92, 0xA4, 0xC0)
ACCENT = RGBColor(0x38, 0xBD, 0xF8)
SCAR = RGBColor(0xFF, 0xC4, 0x00)
DEBRIS = RGBColor(0xA8, 0x55, 0xF7)
OK = RGBColor(0x34, 0xD3, 0x99)

W, H = Inches(13.333), Inches(7.5)


def _blank(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = BG
    return slide


def _text(slide, left, top, width, height, runs, *, align=PP_ALIGN.LEFT, spacing=1.15):
    """runs: list of (text, size, colour, bold)."""
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, (txt, size, colour, bold) in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        r = p.add_run()
        r.text = txt
        r.font.size = Pt(size)
        r.font.color.rgb = colour
        r.font.bold = bold
        r.font.name = "Helvetica Neue"
    return box


def _rule(slide, top):
    bar = slide.shapes.add_shape(1, Inches(0.7), top, Inches(1.5), Pt(3))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    bar.shadow.inherit = False


def _title(slide, title, kicker=None):
    if kicker:
        _text(slide, Inches(0.7), Inches(0.32), Inches(11.9), Inches(0.3),
              [(kicker.upper(), 12, ACCENT, True)])
    _text(slide, Inches(0.7), Inches(0.62), Inches(11.9), Inches(0.7),
          [(title, 30, TEXT, True)])
    _rule(slide, Inches(1.32))


def _panel(slide, left, top, width, height):
    shp = slide.shapes.add_shape(5, left, top, width, height)
    shp.fill.solid()
    shp.fill.fore_color.rgb = PANEL
    shp.line.color.rgb = RGBColor(0x25, 0x33, 0x4D)
    shp.shadow.inherit = False
    return shp


def _bullets(slide, left, top, width, items, size=15, gap=1.45):
    runs = []
    for text, bold in items:
        runs.append((text, size, TEXT if bold else MUTED, bold))
    _text(slide, left, top, width, Inches(4.5), runs, spacing=gap)


def _picture(slide, path: Path, left, top, max_w, max_h):
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
    scale = min(max_w / w, max_h / h)
    pic = slide.shapes.add_picture(str(path), left, top,
                                   width=Emu(int(w * scale)), height=Emu(int(h * scale)))
    return pic


def _figure_card(slide, path: Path, left, top, max_w, max_h):
    """Matplotlib figures are drawn on white. Seat them on a white card so they
    read as a deliberate panel rather than a floating rectangle."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
    pad = Inches(0.16)
    scale = min((max_w - 2 * pad) / w, (max_h - 2 * pad) / h)
    iw, ih = Emu(int(w * scale)), Emu(int(h * scale))
    card = slide.shapes.add_shape(5, left, top, iw + 2 * pad, ih + 2 * pad)
    card.fill.solid()
    card.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    card.line.fill.background()
    card.shadow.inherit = False
    slide.shapes.add_picture(str(path), left + pad, top + pad, width=iw, height=ih)


def _caption(slide, text, left, top, width):
    _text(slide, left, top, width, Inches(0.35), [(text, 11, MUTED, False)])


def _metric(slide, left, top, width, label, value, note, colour=ACCENT, size=22):
    _panel(slide, left, top, width, Inches(1.25))
    _text(slide, left + Inches(0.2), top + Inches(0.12), width - Inches(0.4), Inches(0.25),
          [(label.upper(), 9, MUTED, True)])
    _text(slide, left + Inches(0.2), top + Inches(0.38), width - Inches(0.4), Inches(0.45),
          [(value, size, colour, True)])
    _text(slide, left + Inches(0.2), top + Inches(0.88), width - Inches(0.4), Inches(0.25),
          [(note, 9, MUTED, False)])


# --------------------------------------------------------------------------- #
def build() -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    # ---- 1. Title ---- #
    s = _blank(prs)
    _text(s, Inches(0.9), Inches(2.05), Inches(11.5), Inches(0.4),
          [("REPRODUCTION OF A PEER-REVIEWED METHOD — WORKING IMPLEMENTATION", 13, ACCENT, True)])
    _text(s, Inches(0.9), Inches(2.5), Inches(11.5), Inches(1.5),
          [("Urban Landslide Investigation AI", 46, TEXT, True)])
    _text(s, Inches(0.9), Inches(3.5), Inches(11.5), Inches(1.0),
          [("Reconstructing landslide events from witness reports, site photographs "
            "and rainfall records, using a workflow of foundation models", 19, MUTED, False)])
    _rule(s, Inches(4.55))
    _text(s, Inches(0.9), Inches(4.9), Inches(11.5), Inches(1.2), [
        ("After  Pang, Lo, Leung & Wu (2026). Reconstruction of landslide events in urban "
         "setting using LLM-based Agentic AI with multimodal data.", 13, MUTED, False),
        ("Soils and Foundations 66, 101789  ·  DOI 10.1016/j.sandf.2026.101789  ·  "
         "Open access (CC BY-NC-ND)", 13, MUTED, False),
    ])

    # ---- 2. The problem ---- #
    s = _blank(prs)
    _title(s, "Why this problem resists ordinary deep learning", "the problem")
    _bullets(s, Inches(0.7), Inches(1.75), Inches(5.9), [
        ("Landslide investigation is forensic, not predictive.", True),
        ("The event has already happened. The evidence is scattered, multimodal "
         "and mostly qualitative: what people saw, one or two photographs, and "
         "a rainfall record.", False),
        ("Geotechnics is data-scarce.", True),
        ("There is no corpus of tens of thousands of labelled urban landslide "
         "investigations, so supervised deep learning has nothing to train on.", False),
        ("The knowledge is already in foundation models.", True),
        ("A language model can read a witness statement; a vision model knows "
         "what a truck looks like. What is missing is not training data but "
         "orchestration — and a human at the points that need judgement.", False),
    ])
    _panel(s, Inches(7.0), Inches(1.75), Inches(5.6), Inches(4.4))
    _text(s, Inches(7.3), Inches(2.0), Inches(5.0), Inches(0.4),
          [("THREE KINDS OF EVIDENCE", 11, ACCENT, True)])
    _text(s, Inches(7.3), Inches(2.45), Inches(5.0), Inches(3.4), [
        ("Witness statements", 17, TEXT, True),
        ("unstructured, subjective, but the only record of the sequence of events",
         12, MUTED, False),
        ("", 8, MUTED, False),
        ("Site photographs", 17, SCAR, True),
        ("one oblique photo, no survey, no scale bar", 12, MUTED, False),
        ("", 8, MUTED, False),
        ("Rainfall records", 17, DEBRIS, True),
        ("the usual trigger — but the peak is not always where you expect",
         12, MUTED, False),
    ], spacing=1.2)

    # ---- 3. Architecture ---- #
    s = _blank(prs)
    _title(s, "Four modules, one auditable chain", "system architecture")
    cols = [
        ("MODULE A", "Witness report analysis", ACCENT,
         "PDF / scan → OCR → witness-aware semantic chunking → embeddings → FAISS "
         "→ cosine Top-K → cited summary → reflection → verification → "
         "ROUGE / BERTScore / LLM-judge"),
        ("MODULE B", "Geometry from one photo", SCAR,
         "YOLOv8-Seg (scar, debris) → reference objects → pixel scales s_v, s_h → "
         "H_s, W_s → debris fraction F_d → H_d,ave → V_d → Monte Carlo"),
        ("MODULE C", "Rainfall context", DEBRIS,
         "location + date from the summary → human review → Nominatim geocoding → "
         "±14-day window → daily series → peaks compared against the event date"),
        ("MODULE D", "Consolidated report", OK,
         "a 12-section PDF that names the engine behind every number, carries every "
         "citation, and closes with an explicit limitations section"),
    ]
    x = Inches(0.7)
    for tag, name, colour, body in cols:
        _panel(s, x, Inches(1.8), Inches(2.9), Inches(3.9))
        _text(s, x + Inches(0.25), Inches(2.0), Inches(2.4), Inches(0.3),
              [(tag, 10, colour, True)])
        _text(s, x + Inches(0.25), Inches(2.3), Inches(2.4), Inches(0.6),
              [(name, 16, TEXT, True)])
        _text(s, x + Inches(0.25), Inches(3.1), Inches(2.4), Inches(2.4),
              [(body, 11.5, MUTED, False)], spacing=1.3)
        x += Inches(3.05)
    _text(s, Inches(0.7), Inches(5.95), Inches(11.9), Inches(0.9), [
        ("Two operating modes, never confused.", 14, TEXT, True),
        ("With an API key the paper's LLM pipeline runs. Without one, every "
         "LLM-dependent step falls back to a genuine deterministic algorithm — and "
         "every output in the UI and in the PDF carries a badge naming the engine "
         "that produced it.", 13, MUTED, False),
    ])

    # ---- 4. Module A — retrieval ---- #
    s = _blank(prs)
    _title(s, "From an unstructured report to attributable evidence", "module a · rag")
    _picture(s, SHOT / "03_retrieval.jpg", Inches(0.7), Inches(1.75), Inches(7.6), Inches(5.0))
    _caption(s, "Top-K retrieval over the Kwun Lung Lau (1994) witness report",
             Inches(0.7), Inches(6.78), Inches(7.6))
    _bullets(s, Inches(8.6), Inches(1.85), Inches(4.0), [
        ("7 pages → 33 chunks, 22 witnesses", True),
        ("The chunk boundary is semantic: one coherent observation by one "
         "witness, carrying witness number, name, identity, document and page.", False),
        ("Cosine Top-K = 10", True),
        ("Vectors are L2-normalised, so the FAISS IndexFlatIP inner product "
         "is the cosine similarity shown on screen.", False),
        ("No elbow in the curve", True),
        ("Witness statements rarely score low, which is the argument for a "
         "human-reviewed K rather than an automatic one.", False),
    ], size=13.5, gap=1.3)

    # ---- 5. Module A — citation and verification ---- #
    s = _blank(prs)
    _title(s, "Every sentence cites a witness — and is verified",
           "module a · attribution")
    _picture(s, SHOT / "04_cited_summary.jpg", Inches(0.7), Inches(1.8), Inches(6.3), Inches(4.2))
    _caption(s, "Nine fixed sections, each line ending in [Witness N, Page P]",
             Inches(0.7), Inches(6.05), Inches(6.3))
    _metric(s, Inches(7.4), Inches(1.9), Inches(2.5), "Claims checked", "48",
            "lines in the summary")
    _metric(s, Inches(10.1), Inches(1.9), Inches(2.5), "Supported", "48",
            "traceable to cited evidence", OK)
    _metric(s, Inches(7.4), Inches(3.3), Inches(2.5), "Flagged", "0",
            "need manual review", SCAR)
    _metric(s, Inches(10.1), Inches(3.3), Inches(2.5), "Support rate", "100%",
            "threshold 0.45", OK)
    _text(s, Inches(7.4), Inches(4.85), Inches(5.2), Inches(1.6), [
        ("Verification method", 14, TEXT, True),
        ("Each sentence is matched back to the chunk it cites by lexical "
         "containment and by embedding cosine similarity. A line that fails both "
         "is annotated in place, not deleted — the reviewer needs to see it. "
         "Honest “not found in the uploaded documents” statements are "
         "exempt and excluded from the rate.", 12.5, MUTED, False),
    ], spacing=1.25)

    # ---- 6. Module A — evaluation ---- #
    s = _blank(prs)
    _title(s, "Three metrics that disagree, usefully", "module a · evaluation")
    _metric(s, Inches(0.7), Inches(1.85), Inches(2.8), "ROUGE-1 F1", "0.2973",
            "lexical overlap, stemmed")
    _metric(s, Inches(3.65), Inches(1.85), Inches(2.8), "ROUGE-2 F1", "0.1562",
            "bigram overlap")
    _metric(s, Inches(6.6), Inches(1.85), Inches(2.8), "ROUGE-L F1", "0.1574",
            "longest common subsequence")
    _metric(s, Inches(9.55), Inches(1.85), Inches(3.05), "BERTScore F1", "0.8413",
            "distilbert-base-uncased", OK)
    _bullets(s, Inches(0.7), Inches(3.5), Inches(5.9), [
        ("Low ROUGE is the honest result.", True),
        ("ROUGE counts shared n-grams against a gold-standard summary, so saying "
         "the same facts in different words is punished heavily. Tuning the "
         "reference text to flatter the score would be the actual defect.", False),
        ("BERTScore is the semantic view — and its model is always named.", True),
        ("0.84 from distilbert-base-uncased is not comparable to 0.84 from "
         "roberta-large, so the number is never quoted without the model.", False),
    ], size=13.5, gap=1.3)
    _panel(s, Inches(7.0), Inches(3.5), Inches(5.6), Inches(3.0))
    _text(s, Inches(7.3), Inches(3.72), Inches(5.0), Inches(2.6), [
        ("LLM-as-a-judge — reported as unavailable", 15, SCAR, True),
        ("Five dimensions scored 1–5 at temperature 0: chronological accuracy, "
         "detail and focus, use of evidence, completeness, clarity.", 12.5, MUTED, False),
        ("", 8, MUTED, False),
        ("In Local Mode there is no API key, so the judge cannot run. The app says "
         "so and gives the reason. It is never simulated — a fabricated judge score "
         "would be the easiest lie to tell here and the hardest to detect.",
         12.5, TEXT, False),
    ], spacing=1.25)

    # ---- 7. Module B — segmentation ---- #
    s = _blank(prs)
    _title(s, "Instance segmentation with the authors' own weights",
           "module b · segmentation")
    _picture(s, FIG / "segmentation_overlay.png", Inches(0.7), Inches(1.75),
             Inches(4.3), Inches(5.0))
    _caption(s, "Scar (amber) and debris (violet) masks, with the reference boxes",
             Inches(0.7), Inches(6.85), Inches(4.3))
    _bullets(s, Inches(5.5), Inches(1.85), Inches(7.1), [
        ("Fine-tuned YOLOv8n-Seg — classes landslide scar and landslide debris.", True),
        ("These are the weights released by the authors of the paper. The app "
         "reports the model as landslide-specific only when both class names are "
         "present in the checkpoint, and shows a red warning otherwise. Presenting "
         "a generic YOLO as a landslide detector would be the single most "
         "misleading thing this project could do.", False),
        ("We did not retrain, and do not claim to.", True),
        ("The authors' dataset archive publishes only the first .z01 part of a "
         "split zip, so the 191-image training set cannot be reassembled. That is "
         "stated in the app, the README and the report.", False),
        ("Manual correction is kept, as in §5.2.2 of the paper.", True),
        ("Instances can be excluded and speckle components removed, because "
         "over-segmentation inflates the bounding box and therefore the volume.", False),
    ], size=13.5, gap=1.25)

    # ---- 8. Module B — geometry ---- #
    s = _blank(prs)
    _title(s, "Pixels to metres, and metres to cubic metres", "module b · geometry")
    _panel(s, Inches(0.7), Inches(1.75), Inches(11.9), Inches(1.5))
    _text(s, Inches(1.0), Inches(1.95), Inches(11.3), Inches(1.2), [
        ("s_v = H_v / (y2v − y1v)     s_h = L_h / (x2h − x1h)     "
         "H_s = (y2s − y1s)·s_v     W_s = (x2s − x1s)·s_h", 15, TEXT, True),
        ("F_d from the scar/debris box overlap     H_d,max = F_d·H_s     "
         "H_d,ave = 0.5·H_d,max", 15, ACCENT, True),
        ("V_d = A_pixel · s_v · s_h · H_d,ave · α        α = 1/sin(25°) = 2.3662",
         15, ACCENT, True),
    ], spacing=1.5)
    _metric(s, Inches(0.7), Inches(3.5), Inches(2.85), "Scar height H_s", "73.4 m",
            "from s_v", SCAR)
    _metric(s, Inches(3.75), Inches(3.5), Inches(2.85), "Scar width W_s", "52.5 m",
            "from s_h", SCAR)
    _metric(s, Inches(6.8), Inches(3.5), Inches(2.85), "Avg debris depth", "35.36 m",
            "F_d = 0.964", DEBRIS)
    _metric(s, Inches(9.85), Inches(3.5), Inches(2.75), "Debris volume V_d",
            "145,322 m³", "point estimate", DEBRIS)
    _bullets(s, Inches(0.7), Inches(5.15), Inches(11.9), [
        ("The reference object dominates the error budget.", True),
        ("H_d,ave itself contains s_v, so V_d scales with s_v²·s_h — a 10 % error in "
         "the vertical reference moves the volume by about 21 %. A unit test asserts "
         "exactly that sensitivity. Hence the rule the app enforces everywhere: "
         "no dimension is ever assumed for an unnamed object.", False),
    ], size=13.5, gap=1.3)

    # ---- 9. Module B — Monte Carlo ---- #
    s = _blank(prs)
    _title(s, "Uncertainty, and what we will not pretend to have",
           "module b · monte carlo")
    _figure_card(s, FIG / "volume_histogram.png", Inches(0.7), Inches(1.9), Inches(7.3), Inches(4.0))
    _caption(s, "10,000 parametric samples; 9,928 valid, 72 rejected beyond mean ± 3 SD",
             Inches(0.7), Inches(5.58), Inches(7.3))
    _metric(s, Inches(8.3), Inches(1.95), Inches(4.3), "Median V_d", "144,714 m³",
            "best estimate", DEBRIS)
    _metric(s, Inches(8.3), Inches(3.4), Inches(4.3), "90 % confidence interval",
            "101,750 – 203,392 m³", "from 9,928 valid samples")
    _panel(s, Inches(8.3), Inches(4.85), Inches(4.3), Inches(2.0))
    _text(s, Inches(8.55), Inches(5.05), Inches(3.8), Inches(1.7), [
        ("No LLM ensemble exists here", 14, SCAR, True),
        ("The paper's interval comes from 30 independent LLM estimates at "
         "temperature 1. With no API key there is no ensemble, and the app says so "
         "before you can run anything. What runs instead is labelled parametric "
         "everywhere it appears.", 11.5, MUTED, False),
    ], spacing=1.2)
    _bullets(s, Inches(0.7), Inches(5.95), Inches(7.3), [
        ("The headline is the median, not the mean — a product of uncertain "
         "quantities is right-skewed.", False),
    ], size=13)

    # ---- 10. Module C — rainfall ---- #
    s = _blank(prs)
    _title(s, "Rainfall context — including the inconvenient result",
           "module c · rainfall")
    _figure_card(s, FIG / "rainfall_series.png", Inches(0.7), Inches(1.85), Inches(7.4), Inches(3.6))
    _caption(s, "Daily rainfall, 23 July 1994 ± 14 days, at the nearest resolved grid cell",
             Inches(0.7), Inches(5.58), Inches(7.4))
    _metric(s, Inches(8.4), Inches(1.9), Inches(2.05), "Event day", "38.4 mm",
            "23 Jul 1994", ACCENT, 19)
    _metric(s, Inches(10.58), Inches(1.9), Inches(2.05), "3-day", "97.3 mm",
            "antecedent", SCAR, 19)
    _metric(s, Inches(8.4), Inches(3.3), Inches(2.05), "14-day", "157.4 mm",
            "antecedent", ACCENT, 19)
    _metric(s, Inches(10.58), Inches(3.3), Inches(2.05), "Window peak", "46.9 mm",
            "26 Jul 1994", DEBRIS, 19)
    _panel(s, Inches(8.4), Inches(4.75), Inches(4.2), Inches(1.5))
    _text(s, Inches(8.65), Inches(4.95), Inches(3.7), Inches(1.2), [
        ("The peak came after the event", 14, SCAR, True),
        ("The largest daily total falls three days after the landslide, so the app "
         "states plainly that it did not trigger it.", 11.5, MUTED, False),
    ], spacing=1.2)
    _bullets(s, Inches(0.7), Inches(5.95), Inches(7.4), [
        ("The paper uses Hong Kong CSDI raingauge records, which have no open "
         "key-free API. Three honest routes are offered instead — upload the "
         "authority's CSV, live Open-Meteo ERA5, or cached ERA5 samples — and a "
         "rainfall value is never synthesised. ERA5 is a coarse reanalysis, so its "
         "daily peaks read lower than a nearby gauge; the app says so every time.",
         False),
    ], size=12.5, gap=1.25)

    # ---- 11. Fidelity ---- #
    s = _blank(prs)
    _title(s, "What is reproduced, what is substituted, what is not",
           "honest scope")
    rows = [
        ("RAG pipeline, Top-K = 10, cited summary, reflection, verification",
         "Implemented", OK),
        ("BM25 / DPR retrieval baselines", "Implemented", OK),
        ("ROUGE-1/2/L, BERTScore, LLM-as-a-judge (5 dimensions, 1–5)",
         "Implemented — judge needs a key", OK),
        ("YOLOv8-Seg scar/debris segmentation", "Implemented — authors' weights", OK),
        ("All geometry equations, α = 1/sin(25°), unit-tested by hand",
         "Implemented", OK),
        ("Monte Carlo median + 90 % CI, ±3 SD rejection", "Implemented", OK),
        ("Nominatim geocoding, ±2-week rainfall window", "Implemented", OK),
        ("LlamaParse document ingestion",
         "Substituted — PyMuPDF + pdfplumber + Tesseract", SCAR),
        ("GPT-5.2 as the reasoning model",
         "Configurable — any OpenAI-compatible model", SCAR),
        ("Hong Kong CSDI raingauge records",
         "Substituted — no open API; CSV upload or ERA5", SCAR),
        ("Re-training the 191-image segmentation dataset",
         "Not reproducible — archive is an incomplete zip",
         RGBColor(0xF8, 0x71, 0x71)),
    ]
    y = Inches(1.8)
    for label, verdict, colour in rows:
        _text(s, Inches(0.7), y, Inches(6.6), Inches(0.33), [(label, 12.5, TEXT, False)])
        _text(s, Inches(7.5), y, Inches(5.1), Inches(0.33), [(verdict, 12.5, colour, True)])
        y += Inches(0.42)
    _text(s, Inches(0.7), Inches(6.65), Inches(11.9), Inches(0.5),
          [("No experiment is claimed that was not run, and no deterministic output "
            "is ever presented as a model prediction.", 13, MUTED, True)])

    # ---- 12. Deliverables ---- #
    s = _blank(prs)
    _title(s, "What is delivered, and how to run it", "deliverables")
    _bullets(s, Inches(0.7), Inches(1.8), Inches(5.9), [
        ("A running application, not a prototype.", True),
        ("Six pages: Dashboard, Witness Report Analysis, Landslide Image Analysis, "
         "Rainfall Analysis, Final Investigation Report, About the Research. "
         "No placeholder buttons, no fake processing results.", False),
        ("83 automated tests, all passing.", True),
        ("Geometry expectations were computed by hand from the published formulas "
         "rather than captured from the code's own output.", False),
        ("Sample data, kept separate from research data.", True),
        ("Reconstructed witness reports (labelled as such on every cover page), "
         "four openly licensed photographs with attribution, and real cached "
         "ERA5 rainfall.", False),
        ("Deployment-ready — not yet deployed.", True),
        ("requirements.txt, packages.txt and .streamlit/config.toml are in place "
         "for Hugging Face Spaces or Streamlit Community Cloud.", False),
    ], size=13, gap=1.25)
    _panel(s, Inches(7.0), Inches(1.8), Inches(5.6), Inches(2.4))
    _text(s, Inches(7.3), Inches(2.0), Inches(5.0), Inches(2.0), [
        ("RUN IT", 10, ACCENT, True),
        ("cd ~/Desktop/landslide-investigation-ai", 13, TEXT, False),
        ("source .venv/bin/activate", 13, TEXT, False),
        ("streamlit run app.py", 13, TEXT, False),
        ("", 8, MUTED, False),
        (".venv/bin/python -m pytest -q      → 83 passed", 13, OK, False),
    ], spacing=1.3)
    _panel(s, Inches(7.0), Inches(4.4), Inches(5.6), Inches(2.4))
    _text(s, Inches(7.3), Inches(4.6), Inches(5.0), Inches(2.0), [
        ("DOCUMENTATION", 10, ACCENT, True),
        ("README.md — setup, architecture, datasets, deployment", 12.5, MUTED, False),
        ("PROJECT_EXPLANATION.md — why each decision was taken", 12.5, MUTED, False),
        ("VIVA_QA.md — 30 examination questions with answers", 12.5, MUTED, False),
        ("DEMO_GUIDE.md — step-by-step demonstration script", 12.5, MUTED, False),
        ("outputs/ — the generated PDF investigation report", 12.5, MUTED, False),
    ], spacing=1.35)

    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"Deck written to {path}")
