"""Witness-aware semantic chunking (paper Section 3.1.1, step 2).

The paper develops an *LLM-based semantic splitter* that segments a witness
report into chunks, each carrying the witness number, name, identity and the
corresponding statement, emitted as structured JSON.

This module implements that splitter twice:

* :func:`chunk_with_llm`           - the paper's approach, few-shot prompted.
* :func:`chunk_deterministic`      - a rule-based structural splitter used when
  no LLM API is configured. It locates witness headers, then segments each
  testimony at sentence boundaries, starting a new chunk whenever a new
  temporal marker appears. This is a genuine algorithm, not canned output.

Both return the same :class:`WitnessChunk` objects, each tagged with the engine
that produced it so the UI can state honestly how the chunks were made.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field

from core.document_processor import ParsedDocument
from core.llm_client import LLMClient

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class WitnessChunk:
    """One semantically coherent unit of witness testimony."""

    chunk_id: int
    witness_number: str
    witness_name: str
    witness_identity: str
    statement: str  # verbatim testimony - ONLY this is embedded (paper 3.1.1)
    technical_observation: str
    categories: list[str] = field(default_factory=list)
    time_reference: str | None = None
    source_document: str = ""
    page_number: int = 0
    engine: str = "deterministic"

    @property
    def citation(self) -> str:
        return f"[Witness {self.witness_number}, Page {self.page_number}]"

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Technical-observation lexicon (used by the deterministic splitter and by the
# summariser to organise the report into the sections the paper requires)
# --------------------------------------------------------------------------- #
CATEGORY_LEXICON: dict[str, list[str]] = {
    "seepage": [
        "seep", "seepage", "weephole", "weep hole", "water flow", "muddy water",
        "flooded", "flooding", "gushing", "spring", "discharge", "wet patch",
        "damp", "water running", "drain", "drainage",
    ],
    "cracks_and_damage": [
        "crack", "fissure", "spalling", "bulge", "bulging", "distortion",
        "settlement", "subsid", "tilt", "deform", "displac", "collapse",
        "burst", "topple", "rubble", "masonry", "fell", "falling", "broke",
        "damage", "fracture", "gap", "opening", "hole", "came down", "gave way",
        "wall", "retaining", "debris", "spalled", "detach",
    ],
    "slope_movement": [
        "slid", "slide", "slipping", "creep", "moving", "movement", "shift",
        "shaking", "vibration", "tremor", "sagging", "slumped", "bulged",
    ],
    "unusual_sounds": [
        "sound", "noise", "rumbl", "bang", "explosion", "crack sound", "loud",
        "thunderous", "hissing", "roar", "heard",
    ],
    "rainfall": [
        "rain", "raining", "rainfall", "storm", "downpour", "drizzle",
        "typhoon", "shower", "wet weather", "heavy rain",
    ],
    "warning_signs": [
        "unusual", "abnormal", "strange", "warning", "noticed", "worried",
        "reported it", "complaint", "earlier", "before the",
    ],
    "impact_and_damage": [
        "buried", "injured", "trapped", "killed", "casualt", "fatal", "rescue",
        "evacuat", "blocked", "destroyed", "crushed", "swept", "knocked",
        "buried the", "struck", "victim", "ambulance", "emergency",
    ],
    "slope_maintenance": [
        "inspect", "maintenance", "repair", "chunam", "shotcrete", "tree",
        "pruning", "cut down", "vegetation", "works", "contractor",
    ],
}

# Temporal expressions that justify starting a new chunk.
# The clock patterns absorb an optional "about/around/at" prefix so that a
# leftmost regex match on "At about 8:45 p.m." still captures the meridiem.
_TIME_PATTERNS = [
    r"\b(?:at\s+)?(?:about|around|approximately|shortly before|just before|just after)?\s*"
    r"\d{1,2}[:.]\d{2}\s*(?:a\.?m\.?|p\.?m\.?)",              # (about) 8:45 p.m.
    r"\b\d{1,2}[:.]\d{2}\b",                                    # 8:45
    r"\b\d{1,2}\s*(?:a\.?m\.?|p\.?m\.?)",                     # 8 pm
    r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}",
    r"\b(?:on|before|after)\s+\d{1,2}\s+\w+\s+\d{4}",
    r"\b(?:a few days|two or three days|the day|the night|the evening|the morning|the afternoon|earlier|later|that night|the previous day|the following day)\b",
]
_TIME_RE = re.compile("|".join(_TIME_PATTERNS), re.IGNORECASE)

# Witness header forms seen in GEO-style investigation reports.
_WITNESS_HEADER_RES = [
    re.compile(
        r"^\s*(?:WITNESS|Witness)\s*(?:No\.?|Number|#)?\s*(\d{1,3})\s*[:.–—-]?\s*(.*)$"
    ),
    re.compile(r"^\s*(?:No\.?|#)\s*(\d{1,3})\s*[:.–—-]\s*(.+)$"),
    re.compile(r"^\s*\[(\d{1,3})\]\s*(.*)$"),
]

_IDENTITY_HINTS = [
    "resident", "caretaker", "shopkeeper", "passer-by", "passerby", "pedestrian",
    "security guard", "guard", "watchman", "worker", "engineer", "police",
    "fireman", "firefighter", "driver", "student", "teacher", "cleaner",
    "injured", "victim", "witness", "officer", "contractor", "neighbour",
    "neighbor", "shop owner", "hawker", "emergency responder",
]


def classify_categories(text: str) -> list[str]:
    """Return the technical categories a statement touches on."""
    low = text.lower()
    hits = [cat for cat, words in CATEGORY_LEXICON.items() if any(w in low for w in words)]
    return hits


def extract_time_reference(text: str) -> str | None:
    m = _TIME_RE.search(text)
    return m.group(0).strip() if m else None


def _guess_identity(header_rest: str, body: str) -> str:
    blob = f"{header_rest} {body[:300]}".lower()
    for hint in _IDENTITY_HINTS:
        if hint in blob:
            return hint
    return "unspecified"


def _guess_name(header_rest: str) -> str:
    """Pull a name out of a witness header line like 'Mr Chan Tai Man, resident'."""
    rest = header_rest.strip().strip("-–—:")
    if not rest:
        return "Not stated"
    # Name is usually the part before the first comma / parenthesis.
    name = re.split(r"[,(–—]|\s+-\s+", rest)[0].strip()
    name = re.sub(r"\s*\((?:aged?\s*\d+)\)\s*", "", name).strip()
    if not name or len(name) > 60:
        return "Not stated"
    # Reject fragments that are clearly narrative rather than a name.
    if len(name.split()) > 6:
        return "Not stated"
    return name


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z“\"(])")


def split_sentences(text: str) -> list[str]:
    """Lightweight sentence splitter that respects common abbreviations."""
    protected = text
    for abbr in ("Mr.", "Mrs.", "Ms.", "Dr.", "No.", "a.m.", "p.m.", "approx.", "Fig.", "St."):
        protected = protected.replace(abbr, abbr.replace(".", "\u0001"))
    parts = _SENT_SPLIT_RE.split(protected)
    return [p.replace("\u0001", ".").strip() for p in parts if p.strip()]


# --------------------------------------------------------------------------- #
# Deterministic (rule-based) splitter - Local Mode
# --------------------------------------------------------------------------- #
def _find_witness_blocks(doc: ParsedDocument) -> list[tuple[str, str, str, int, str]]:
    """Locate witness blocks across the document.

    Returns tuples of (witness_number, name, identity, page_number, body_text).
    """
    # Each entry: [number, name, header_rest, page_number, body_lines]
    blocks: list[list] = []
    current: list | None = None

    for page in doc.pages:
        for raw_line in page.text.splitlines():
            line = raw_line.rstrip()
            if not line.strip():
                if current is not None:
                    current[4].append("")
                continue

            matched = None
            for rx in _WITNESS_HEADER_RES:
                m = rx.match(line)
                if m:
                    matched = m
                    break

            if matched:
                if current is not None:
                    blocks.append(current)
                number = matched.group(1)
                rest = matched.group(2) if matched.lastindex and matched.lastindex >= 2 else ""
                # The header line carries the name/identity only; it is NOT testimony,
                # so it is kept out of the body that gets embedded and cited.
                current = [number, _guess_name(rest), rest, page.page_number, []]
            elif current is not None:
                current[4].append(line)

    if current is not None:
        blocks.append(current)

    out: list[tuple[str, str, str, int, str]] = []
    for number, name, header_rest, page_no, lines in blocks:
        body = "\n".join(lines).strip()
        out.append((number, name, _guess_identity(header_rest, body), page_no, body))
    return out


def _segment_testimony(body: str, max_chars: int = 420) -> list[str]:
    """Split one witness's testimony into semantically coherent segments.

    A new segment starts when a sentence introduces a fresh temporal marker, or
    when the running segment would exceed ``max_chars``.
    """
    sentences = split_sentences(re.sub(r"\s+", " ", body).strip())
    segments: list[str] = []
    buf: list[str] = []

    for sent in sentences:
        starts_new_time = bool(_TIME_RE.match(sent)) or bool(
            _TIME_RE.search(sent[:60])
        )
        pending_len = len(" ".join(buf)) + len(sent)
        if buf and (starts_new_time or pending_len > max_chars):
            segments.append(" ".join(buf).strip())
            buf = [sent]
        else:
            buf.append(sent)
    if buf:
        segments.append(" ".join(buf).strip())

    return [s for s in segments if len(s) >= 25]


def _derive_observation(statement: str, categories: list[str]) -> str:
    """Summarise the engineering relevance of a statement without inventing facts."""
    if not categories:
        return "No specific technical observation identified in this statement."
    pretty = {
        "seepage": "seepage / water-related observation",
        "cracks_and_damage": "cracking or structural damage",
        "slope_movement": "slope or structure movement",
        "unusual_sounds": "unusual sounds preceding or during failure",
        "rainfall": "rainfall condition",
        "warning_signs": "possible early warning sign",
        "impact_and_damage": "impact / consequence of the failure",
        "slope_maintenance": "slope maintenance or vegetation works",
    }
    labels = [pretty.get(c, c) for c in categories]
    time_ref = extract_time_reference(statement)
    suffix = f" reported at/around '{time_ref}'" if time_ref else ""
    return "Relates to " + ", ".join(labels) + suffix + "."


def chunk_deterministic(doc: ParsedDocument) -> list[WitnessChunk]:
    """Rule-based witness-aware splitter (Local Mode)."""
    chunks: list[WitnessChunk] = []
    blocks = _find_witness_blocks(doc)

    if not blocks:
        # No witness headers found: fall back to page-level paragraph segments
        # so the pipeline still produces usable, page-cited chunks.
        cid = 1
        for page in doc.pages:
            for seg in _segment_testimony(page.text):
                cats = classify_categories(seg)
                chunks.append(
                    WitnessChunk(
                        chunk_id=cid,
                        witness_number="unattributed",
                        witness_name="Not stated",
                        witness_identity="unspecified",
                        statement=seg,
                        technical_observation=_derive_observation(seg, cats),
                        categories=cats,
                        time_reference=extract_time_reference(seg),
                        source_document=doc.filename,
                        page_number=page.page_number,
                        engine="deterministic",
                    )
                )
                cid += 1
        return chunks

    cid = 1
    for number, name, identity, page_no, body in blocks:
        for seg in _segment_testimony(body):
            cats = classify_categories(seg)
            chunks.append(
                WitnessChunk(
                    chunk_id=cid,
                    witness_number=number,
                    witness_name=name,
                    witness_identity=identity,
                    statement=seg,
                    technical_observation=_derive_observation(seg, cats),
                    categories=cats,
                    time_reference=extract_time_reference(seg),
                    source_document=doc.filename,
                    page_number=page_no,
                    engine="deterministic",
                )
            )
            cid += 1
    return chunks


# --------------------------------------------------------------------------- #
# LLM splitter - API Mode (reproduces the paper)
# --------------------------------------------------------------------------- #
SPLITTER_SYSTEM = (
    "You are a geotechnical forensic analyst preparing witness testimony for a "
    "landslide investigation. You segment witness reports into structured JSON "
    "chunks. You never invent, embellish or paraphrase testimony: the "
    "'statement' field must be copied verbatim from the source text."
)

SPLITTER_USER_TEMPLATE = """Split the witness report text below into semantically coherent chunks.

Rules:
1. Each chunk covers ONE witness and ONE coherent observation or moment in time.
2. Copy the testimony VERBATIM into "statement". Do not rewrite it.
3. If the witness number, name or identity is absent, use "Not stated".
4. "technical_observation" is YOUR short note on the engineering relevance.
5. "categories" must be drawn from: {categories}
6. Return ONLY a JSON object of the form {{"chunks": [...]}}.

Example of one chunk:
{{"witness_number": "14", "witness_name": "Not stated", "witness_identity": "resident",
  "statement": "He noticed yellowish muddy water flowing from a weephole about 8 inches above ground level.",
  "technical_observation": "Pre-failure seepage of soil-laden water through the wall weepholes.",
  "categories": ["seepage", "warning_signs"], "time_reference": "two or three days before 23 July 1994"}}

Source document: {filename}
Page number: {page_number}

TEXT:
\"\"\"
{page_text}
\"\"\"
"""


def chunk_with_llm(doc: ParsedDocument, client: LLMClient) -> tuple[list[WitnessChunk], list[str]]:
    """LLM-based semantic splitter (paper Section 3.1.1). Page-by-page."""
    if not client.available:
        raise RuntimeError("LLM client unavailable")

    chunks: list[WitnessChunk] = []
    errors: list[str] = []
    cid = 1

    for page in doc.pages:
        if page.char_count < 40:
            continue
        user = SPLITTER_USER_TEMPLATE.format(
            categories=", ".join(CATEGORY_LEXICON.keys()),
            filename=doc.filename,
            page_number=page.page_number,
            page_text=page.text[:12000],
        )
        data, resp = client.chat_json(SPLITTER_SYSTEM, user, temperature=0.0)
        if data is None:
            errors.append(f"Page {page.page_number}: {resp.error}")
            continue
        items = data.get("chunks", data) if isinstance(data, dict) else data
        if not isinstance(items, list):
            errors.append(f"Page {page.page_number}: unexpected JSON shape")
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            statement = str(item.get("statement", "")).strip()
            if len(statement) < 15:
                continue
            cats = item.get("categories") or classify_categories(statement)
            if isinstance(cats, str):
                cats = [cats]
            chunks.append(
                WitnessChunk(
                    chunk_id=cid,
                    witness_number=str(item.get("witness_number", "Not stated")),
                    witness_name=str(item.get("witness_name", "Not stated")),
                    witness_identity=str(item.get("witness_identity", "unspecified")),
                    statement=statement,
                    technical_observation=str(item.get("technical_observation", "")).strip()
                    or _derive_observation(statement, list(cats)),
                    categories=[str(c) for c in cats],
                    time_reference=item.get("time_reference") or extract_time_reference(statement),
                    source_document=doc.filename,
                    page_number=page.page_number,
                    engine="llm",
                )
            )
            cid += 1

    return chunks, errors


def build_chunks(
    doc: ParsedDocument, client: LLMClient | None = None, *, prefer_llm: bool = True
) -> tuple[list[WitnessChunk], str, list[str]]:
    """Chunk a document, using the LLM splitter when possible.

    Returns ``(chunks, engine_used, warnings)``.
    """
    warnings: list[str] = []
    if prefer_llm and client is not None and client.available:
        try:
            chunks, errors = chunk_with_llm(doc, client)
            warnings.extend(errors)
            if chunks:
                return chunks, "llm", warnings
            warnings.append("LLM splitter returned no chunks; using the rule-based splitter.")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"LLM splitter failed ({exc}); using the rule-based splitter.")
    return chunk_deterministic(doc), "deterministic", warnings


def chunks_to_json(chunks: list[WitnessChunk]) -> str:
    return json.dumps([c.to_dict() for c in chunks], indent=2, ensure_ascii=False)
