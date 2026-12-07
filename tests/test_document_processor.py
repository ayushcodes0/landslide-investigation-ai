"""Tests for PDF ingestion, header stripping and witness chunking."""
from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import SAMPLE_REPORTS_DIR
from core.document_processor import PageText, parse_pdf, parse_text_file, strip_running_headers
from core.semantic_chunker import (
    chunk_deterministic,
    chunks_to_json,
    classify_categories,
    extract_time_reference,
    split_sentences,
)

SAMPLE = SAMPLE_REPORTS_DIR / "KwunLungLau_1994_WitnessReport_DEMO.pdf"
SCANNED = SAMPLE_REPORTS_DIR / "KwunLungLau_1994_SCANNED_for_OCR_DEMO.pdf"

pytestmark = pytest.mark.skipif(
    not SAMPLE.exists(), reason="run `python scripts/make_sample_data.py` first"
)


# --------------------------------------------------------------------------- #
def test_parse_sample_pdf():
    doc = parse_pdf(SAMPLE)
    assert doc.page_count >= 5
    assert doc.total_chars > 4_000
    assert not doc.used_ocr          # the sample has a real text layer
    assert all(p.page_number == i + 1 for i, p in enumerate(doc.pages))
    assert "PAGE 1" in doc.full_text


def test_markdown_rendition_includes_page_headings():
    doc = parse_pdf(SAMPLE)
    md = doc.as_markdown()
    assert "## Page 1" in md
    assert f"## Page {doc.page_count}" in md


def test_running_headers_are_stripped():
    pages = [
        PageText(i, f"DEMONSTRATION DATASET banner\nWitness text {i}\nPage {i}", "text-layer")
        for i in range(1, 6)
    ]
    removed = strip_running_headers(pages)
    assert removed  # the banner and the page-number line repeat on every page
    assert all("DEMONSTRATION DATASET banner" not in p.text for p in pages)
    assert all(f"Page {p.page_number}" not in p.text for p in pages)
    # Body text that merely contains a varying number must survive.
    assert all(f"Witness text {p.page_number}" in p.text for p in pages)


def test_numbered_body_text_is_never_mistaken_for_pagination():
    """Witness statements in the page BODY must survive even when they repeat
    a numbered pattern, because only page edges are considered."""
    pages = [
        PageText(
            i,
            f"Report header\n"
            f"WITNESS {i} - a resident\n"
            f"He saw muddy water at {i}:30 p.m.\n"
            f"Page {i}",
            "text-layer",
        )
        for i in range(1, 7)
    ]
    strip_running_headers(pages)
    for p in pages:
        assert f"WITNESS {p.page_number}" in p.text
        assert f"{p.page_number}:30 p.m." in p.text
        assert "Report header" not in p.text


def test_running_header_stripping_leaves_short_documents_alone():
    pages = [PageText(1, "only page\nbanner", "text-layer"),
             PageText(2, "second page\nbanner", "text-layer")]
    assert strip_running_headers(pages) == []
    assert "banner" in pages[0].text


def test_parse_text_file(tmp_path: Path):
    p = tmp_path / "report.txt"
    p.write_text("WITNESS 1 - Mr A, resident\nHe saw muddy water." * 60, encoding="utf-8")
    doc = parse_text_file(p, chars_per_page=500)
    assert doc.page_count > 1
    assert doc.parser == "plain-text reader"


# --------------------------------------------------------------------------- #
def test_chunking_recovers_every_witness():
    doc = parse_pdf(SAMPLE)
    chunks = chunk_deterministic(doc)
    assert len(chunks) >= 20
    numbers = {int(c.witness_number) for c in chunks if str(c.witness_number).isdigit()}
    assert numbers == set(range(1, 23))      # the sample has 22 witnesses


def test_chunks_carry_full_provenance():
    doc = parse_pdf(SAMPLE)
    for c in chunk_deterministic(doc):
        assert c.statement.strip()
        assert c.source_document == SAMPLE.name
        assert c.page_number >= 1
        assert c.citation.startswith("[Witness ")
        assert c.engine == "deterministic"


def test_witness_header_is_not_embedded_in_the_statement():
    """The header line carries the name/identity and must not become evidence."""
    doc = parse_pdf(SAMPLE)
    for c in chunk_deterministic(doc):
        assert not c.statement.startswith("WITNESS ")
        assert ", local resident At about" not in c.statement


def test_page_footer_text_does_not_leak_into_statements():
    doc = parse_pdf(SAMPLE)
    for c in chunk_deterministic(doc):
        assert "DEMONSTRATION DATASET" not in c.statement


def test_chunks_serialise_to_json():
    doc = parse_pdf(SAMPLE)
    payload = chunks_to_json(chunk_deterministic(doc))
    import json

    data = json.loads(payload)
    assert isinstance(data, list) and data
    assert {"witness_number", "statement", "page_number"} <= set(data[0])


# --------------------------------------------------------------------------- #
def test_category_classification():
    assert "seepage" in classify_categories("yellowish muddy water seeping from a weephole")
    assert "rainfall" in classify_categories("there was heavy rain before the failure")
    assert "unusual_sounds" in classify_categories("he heard a loud thunderous sound")
    assert classify_categories("he walked to the market for lunch") == []


def test_time_reference_extraction():
    # The optional "about/at" prefix is absorbed so the meridiem is not lost.
    assert extract_time_reference("At about 8:45 p.m. he heard a sound") == "At about 8:45 p.m."
    assert extract_time_reference("at 11:15 a.m. he saw seepage") == "at 11:15 a.m."
    assert extract_time_reference("8:50 p.m.") == "8:50 p.m."
    assert extract_time_reference("No time is given here") is None


def test_sentence_splitter_respects_abbreviations():
    s = split_sentences("At 8:45 p.m. the wall moved. Mr. Chan ran away. He was safe.")
    assert len(s) == 3
    assert s[0].endswith("moved.")


# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not SCANNED.exists(), reason="scanned sample missing")
def test_scanned_pdf_has_no_text_layer_and_is_handled():
    """The scanned sample must either be OCR'd or reported honestly, never silently empty."""
    doc = parse_pdf(SCANNED, enable_ocr=False)
    assert all(p.source == "ocr-unavailable" for p in doc.pages)
    assert doc.warnings
