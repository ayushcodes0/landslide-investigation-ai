"""Generate the demonstration datasets shipped with the project.

Creates:
  * Two searchable witness-report PDFs (Kwun Lung Lau 1994, Po Shan Road 1972).
  * One *scanned* (image-only) PDF to exercise the OCR path.
  * A reference summary used by the ROUGE / BERTScore evaluation.
  * A rainfall CSV downloaded from the Open-Meteo ERA5 archive (real data).

Run:  python scripts/make_sample_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import SAMPLE_RAINFALL_DIR, SAMPLE_REPORTS_DIR  # noqa: E402
from scripts.witness_data import (  # noqa: E402
    KWUN_LUNG_LAU_HEADER,
    KWUN_LUNG_LAU_REFERENCE_SUMMARY,
    KWUN_LUNG_LAU_WITNESSES,
    PO_SHAN_HEADER,
    PO_SHAN_WITNESSES,
)


def build_report_pdf(path: Path, header: str, witnesses, witnesses_per_page: int = 4) -> None:
    """Render a witness report as a searchable, page-structured PDF."""
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleX", parent=styles["Heading1"], fontSize=14, leading=18, spaceAfter=8
    )
    meta_style = ParagraphStyle(
        "Meta", parent=styles["BodyText"], fontName="Courier", fontSize=8.5, leading=11
    )
    witness_style = ParagraphStyle(
        "WitnessHead", parent=styles["Heading2"], fontSize=11, leading=14,
        spaceBefore=10, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyX", parent=styles["BodyText"], fontSize=9.5, leading=13.5,
        alignment=TA_JUSTIFY, spaceAfter=5,
    )

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.drawString(20 * mm, 12 * mm, "DEMONSTRATION DATASET — not an original investigation record")
        canvas.drawRightString(190 * mm, 12 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(path), pagesize=A4,
        leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=20 * mm,
        title=path.stem, author="Landslide Investigation AI — demonstration dataset",
    )

    story = [Paragraph(header.splitlines()[0], title_style)]
    story.append(Paragraph("<br/>".join(
        line.replace("&", "&amp;").replace("<", "&lt;") for line in header.splitlines()[1:]
    ), meta_style))
    story.append(Spacer(1, 8))
    story.append(PageBreak())

    for i, (number, name, identity, paragraphs) in enumerate(witnesses):
        if i and i % witnesses_per_page == 0:
            story.append(PageBreak())
        story.append(Paragraph(f"WITNESS {number} — {name}, {identity}", witness_style))
        for para in paragraphs:
            story.append(Paragraph(para.replace("&", "&amp;").replace("<", "&lt;"), body_style))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def build_scanned_pdf(source_pdf: Path, out_pdf: Path, pages: int = 2, dpi: int = 160) -> None:
    """Rasterise the first pages of a PDF so there is no text layer (OCR demo)."""
    import fitz

    src = fitz.open(str(source_pdf))
    out = fitz.open()
    zoom = dpi / 72.0
    for i in range(min(pages, src.page_count)):
        pix = src.load_page(i).get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        page = out.new_page(width=pix.width * 72 / dpi, height=pix.height * 72 / dpi)
        page.insert_image(page.rect, stream=pix.tobytes("png"))
    out.save(str(out_pdf))
    out.close()
    src.close()


def fetch_rainfall_csv(
    out_csv: Path, lat: float, lon: float, start: str, end: str, label: str
) -> bool:
    """Download real ERA5 daily precipitation from the Open-Meteo archive."""
    import csv
    import json
    import urllib.parse
    import urllib.request

    params = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        "daily": "precipitation_sum", "timezone": "Asia/Hong_Kong",
    })
    url = f"https://archive-api.open-meteo.com/v1/archive?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "landslide-investigation-ai/1.0"})
    try:
        payload = json.load(urllib.request.urlopen(req, timeout=40))
    except Exception as exc:  # noqa: BLE001
        print(f"  ! rainfall download failed: {exc}")
        return False

    daily = payload.get("daily", {})
    dates = daily.get("time", [])
    values = daily.get("precipitation_sum", [])
    if not dates:
        print("  ! rainfall response contained no data")
        return False

    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "station", "rainfall_mm"])
        for d, v in zip(dates, values):
            w.writerow([d, label, "" if v is None else v])
    print(f"  + {out_csv.name}: {len(dates)} days, grid point "
          f"{payload.get('latitude')},{payload.get('longitude')}")
    return True


def main() -> None:
    print("Building demonstration witness reports...")
    klh = SAMPLE_REPORTS_DIR / "KwunLungLau_1994_WitnessReport_DEMO.pdf"
    build_report_pdf(klh, KWUN_LUNG_LAU_HEADER, KWUN_LUNG_LAU_WITNESSES)
    print(f"  + {klh.name}")

    psr = SAMPLE_REPORTS_DIR / "PoShanRoad_1972_WitnessReport_DEMO.pdf"
    build_report_pdf(psr, PO_SHAN_HEADER, PO_SHAN_WITNESSES, witnesses_per_page=3)
    print(f"  + {psr.name}")

    scanned = SAMPLE_REPORTS_DIR / "KwunLungLau_1994_SCANNED_for_OCR_DEMO.pdf"
    build_scanned_pdf(klh, scanned, pages=3)
    print(f"  + {scanned.name} (image-only, exercises the OCR path)")

    ref = SAMPLE_REPORTS_DIR / "KwunLungLau_1994_REFERENCE_SUMMARY.txt"
    ref.write_text(KWUN_LUNG_LAU_REFERENCE_SUMMARY, encoding="utf-8")
    print(f"  + {ref.name} (reference text for ROUGE / BERTScore)")

    print("Downloading real ERA5 rainfall data (Open-Meteo archive)...")
    fetch_rainfall_csv(
        SAMPLE_RAINFALL_DIR / "kwun_lung_lau_1994_era5_daily.csv",
        22.280177, 114.1273863, "1994-07-09", "1994-08-06", "ERA5 grid @ Kwun Lung Lau",
    )
    fetch_rainfall_csv(
        SAMPLE_RAINFALL_DIR / "po_shan_road_1972_era5_daily.csv",
        22.2755, 114.1480, "1972-06-04", "1972-07-02", "ERA5 grid @ Po Shan Road",
    )
    print("Done.")


if __name__ == "__main__":
    main()
