"""OCR support for non-searchable (image-based) PDF pages.

The paper (Section 3.1.1, step 1) notes that witness statements are sometimes
stored as scanned/screenshot PDFs, which must be made text-searchable before
they can be chunked. The authors used LlamaParse's agentic parsing mode; that
is a paid hosted service, so this project uses a local Tesseract pipeline
instead. The behaviour is equivalent for our purposes: a page with no
extractable text layer is rasterised and passed through OCR.
"""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class OCRStatus:
    available: bool
    engine: str
    detail: str


def ocr_status() -> OCRStatus:
    """Report whether a local OCR engine is usable."""
    try:
        import pytesseract  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return OCRStatus(False, "none", f"pytesseract not importable ({exc})")

    binary = shutil.which("tesseract")
    if not binary:
        return OCRStatus(
            False,
            "none",
            "The 'tesseract' binary is not on PATH. Install it with "
            "`brew install tesseract` (macOS) or `apt-get install tesseract-ocr` (Linux).",
        )
    try:
        import pytesseract

        version = str(pytesseract.get_tesseract_version())
    except Exception as exc:  # noqa: BLE001
        return OCRStatus(False, "tesseract", f"tesseract found but unusable: {exc}")
    return OCRStatus(True, "tesseract", f"Tesseract {version} at {binary}")


def ocr_image(pil_image, lang: str = "eng") -> str:
    """Run OCR over a PIL image and return the recognised text."""
    status = ocr_status()
    if not status.available:
        raise RuntimeError(status.detail)
    import pytesseract

    return pytesseract.image_to_string(pil_image, lang=lang)


def ocr_pdf_page(pdf_path: str, page_number: int, dpi: int = 200, lang: str = "eng") -> str:
    """Rasterise a single PDF page with PyMuPDF and OCR it.

    ``page_number`` is 1-indexed to match how pages are cited in reports.
    """
    import fitz  # PyMuPDF
    from PIL import Image

    with fitz.open(pdf_path) as doc:
        if not 1 <= page_number <= doc.page_count:
            raise IndexError(f"page {page_number} out of range (1..{doc.page_count})")
        page = doc.load_page(page_number - 1)
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return ocr_image(image, lang=lang)
