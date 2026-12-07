"""PDF ingestion and structure-preserving text extraction (paper Section 3.1.1).

Produces a :class:`ParsedDocument` that keeps page boundaries intact, because
every downstream citation in the generated report must carry a page number.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# A page with fewer than this many extractable characters is treated as
# image-based and routed to OCR.
MIN_CHARS_FOR_TEXT_LAYER = 40


@dataclass
class PageText:
    page_number: int  # 1-indexed
    text: str
    source: str  # "text-layer" | "ocr" | "ocr-unavailable"
    char_count: int = 0
    tables: list[list[list[str]]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.char_count = len(self.text.strip())


@dataclass
class ParsedDocument:
    filename: str
    path: str
    pages: list[PageText]
    page_count: int
    used_ocr: bool
    parser: str
    warnings: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(
            f"[[PAGE {p.page_number}]]\n{p.text.strip()}" for p in self.pages if p.text.strip()
        )

    @property
    def total_chars(self) -> int:
        return sum(p.char_count for p in self.pages)

    def page(self, number: int) -> PageText | None:
        for p in self.pages:
            if p.page_number == number:
                return p
        return None

    def as_markdown(self) -> str:
        """Semi-structured Markdown rendition, as the paper's ingestion step does."""
        out: list[str] = [f"# {self.filename}", ""]
        for p in self.pages:
            out.append(f"## Page {p.page_number}")
            out.append(p.text.strip())
            for table in p.tables:
                if not table:
                    continue
                header = table[0]
                out.append("")
                out.append("| " + " | ".join(str(c or "") for c in header) + " |")
                out.append("|" + "---|" * len(header))
                for row in table[1:]:
                    out.append("| " + " | ".join(str(c or "") for c in row) + " |")
            out.append("")
        return "\n".join(out)


def _extract_tables(pdf_path: str) -> dict[int, list[list[list[str]]]]:
    """Extract tables per page with pdfplumber (best-effort)."""
    tables: dict[int, list[list[list[str]]]] = {}
    try:
        import pdfplumber
    except Exception as exc:  # noqa: BLE001
        logger.info("pdfplumber unavailable, skipping table extraction: %s", exc)
        return tables
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for idx, page in enumerate(pdf.pages, start=1):
                found = page.extract_tables() or []
                cleaned = [
                    [[(cell or "").strip() for cell in row] for row in tbl]
                    for tbl in found
                    if tbl
                ]
                if cleaned:
                    tables[idx] = cleaned
    except Exception as exc:  # noqa: BLE001
        logger.warning("table extraction failed for %s: %s", pdf_path, exc)
    return tables


def strip_running_headers(
    pages: list[PageText], min_fraction: float = 0.5, edge_lines: int = 2
) -> list[str]:
    """Remove headers/footers that repeat across most pages.

    Scanned and generated reports stamp every page with the same banner, which
    would otherwise be swept into witness statements and then cited as evidence.

    Only the first and last ``edge_lines`` non-empty lines of each page are
    considered. Body text is never a candidate, so a numbered statement in the
    middle of a page cannot be mistaken for pagination.
    """
    if len(pages) < 3:
        return []

    def edges(text: str) -> set[str]:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        # On a short page every line would otherwise count as an edge, which
        # would let body text be mistaken for a running header.
        n = edge_lines if len(lines) > 2 * edge_lines else 1
        candidates = lines[:n] + lines[-n:]
        return {c for c in candidates if 3 < len(c) < 200}

    counts: dict[str, int] = {}
    for page in pages:
        for line in edges(page.text):
            normalised = re.sub(r"\d+", "#", line)
            counts[normalised] = counts.get(normalised, 0) + 1

    threshold = max(2, int(len(pages) * min_fraction))
    repeated = {k for k, v in counts.items() if v >= threshold}
    if not repeated:
        return []

    for page in pages:
        edge_set = edges(page.text)
        kept = [
            line
            for line in page.text.splitlines()
            if not (
                line.strip() in edge_set
                and re.sub(r"\d+", "#", line.strip()) in repeated
            )
        ]
        page.text = "\n".join(kept)
        page.char_count = len(page.text.strip())
    return sorted(repeated)


def parse_pdf(path: str | Path, *, enable_ocr: bool = True, ocr_dpi: int = 200) -> ParsedDocument:
    """Parse a PDF into per-page text, falling back to OCR for scanned pages."""
    import fitz  # PyMuPDF

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    warnings: list[str] = []
    pages: list[PageText] = []
    used_ocr = False

    tables_by_page = _extract_tables(str(path))

    with fitz.open(str(path)) as doc:
        page_count = doc.page_count
        for i in range(page_count):
            page = doc.load_page(i)
            text = page.get_text("text") or ""
            source = "text-layer"
            if len(text.strip()) < MIN_CHARS_FOR_TEXT_LAYER:
                if enable_ocr:
                    from core.ocr_processor import ocr_pdf_page, ocr_status

                    status = ocr_status()
                    if status.available:
                        try:
                            text = ocr_pdf_page(str(path), i + 1, dpi=ocr_dpi)
                            source = "ocr"
                            used_ocr = True
                        except Exception as exc:  # noqa: BLE001
                            source = "ocr-unavailable"
                            warnings.append(f"Page {i + 1}: OCR failed ({exc}).")
                    else:
                        source = "ocr-unavailable"
                        warnings.append(f"Page {i + 1}: no text layer and OCR unavailable. {status.detail}")
                else:
                    source = "ocr-unavailable"
                    warnings.append(f"Page {i + 1}: no text layer and OCR disabled.")
            pages.append(
                PageText(
                    page_number=i + 1,
                    text=text,
                    source=source,
                    tables=tables_by_page.get(i + 1, []),
                )
            )

    removed = strip_running_headers(pages)
    if removed:
        warnings.append(
            f"Removed {len(removed)} repeated running header/footer line(s) before chunking."
        )

    return ParsedDocument(
        filename=path.name,
        path=str(path),
        pages=pages,
        page_count=page_count,
        used_ocr=used_ocr,
        parser="PyMuPDF + pdfplumber" + (" + Tesseract OCR" if used_ocr else ""),
        warnings=warnings,
    )


def parse_text_file(path: str | Path, chars_per_page: int = 3500) -> ParsedDocument:
    """Parse a plain-text witness report, splitting into pseudo-pages."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8", errors="replace")
    chunks = [raw[i : i + chars_per_page] for i in range(0, max(len(raw), 1), chars_per_page)] or [""]
    pages = [PageText(page_number=i + 1, text=c, source="text-layer") for i, c in enumerate(chunks)]
    return ParsedDocument(
        filename=path.name,
        path=str(path),
        pages=pages,
        page_count=len(pages),
        used_ocr=False,
        parser="plain-text reader",
    )


def parse_any(path: str | Path, *, enable_ocr: bool = True) -> ParsedDocument:
    """Dispatch on file extension."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return parse_pdf(path, enable_ocr=enable_ocr)
    if path.suffix.lower() in {".txt", ".md"}:
        return parse_text_file(path)
    raise ValueError(f"Unsupported document type: {path.suffix}")
