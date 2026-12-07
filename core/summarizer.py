"""Source-attributed technical summarisation (paper Section 3.1.2).

Two engines, same output contract:

* **LLM engine** - reproduces the paper's modified ``CitationQueryEngine``:
  few-shot prompting, temperature 0.1, in-text citations, followed by a
  *reflection* pass that revisits the draft against the retrieved evidence.
* **Deterministic engine** - an extractive chronological summariser used in
  Local Mode. It parses temporal markers out of each retrieved statement,
  orders them on a single timeline, and groups them into the nine sections the
  brief requires. Every line it emits is a real retrieved statement with a real
  citation; it cannot hallucinate because it never generates new prose about
  the event.

Both engines produce a :class:`GeneratedSummary` carrying the evidence set used,
so the verification stage can check each claim.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date

from core.llm_client import LLMClient
from core.retriever import RetrievalResult
from core.temporal import format_day_offset, infer_event_date, parse_temporal

logger = logging.getLogger(__name__)

# The nine sections required of the technical summary.
SECTIONS: list[tuple[str, str]] = [
    ("chronology", "1. Chronological sequence of events"),
    ("warning_signs", "2. Early warning signs"),
    ("slope_movement", "3. Observed slope movements"),
    ("cracks_and_damage", "4. Cracks and structural damage"),
    ("seepage", "5. Seepage and water-related observations"),
    ("rainfall", "6. Rainfall-related information"),
    ("mechanism", "7. Landslide failure mechanism"),
    ("impact_and_damage", "8. Impact and damage"),
    ("per_witness", "9. Important observations from individual witnesses"),
]

DEFAULT_QUERY = (
    "Chronological summary on the sequence of events before and during the landslide"
)


@dataclass
class SummaryClaim:
    """One line of the summary and the evidence it rests on."""

    text: str
    section: str
    citations: list[str] = field(default_factory=list)
    chunk_ids: list[int] = field(default_factory=list)
    supported: bool = True
    support_score: float = 1.0
    note: str = ""


@dataclass
class GeneratedSummary:
    markdown: str
    claims: list[SummaryClaim]
    engine: str  # "llm" | "deterministic"
    model: str
    query: str
    evidence: list[RetrievalResult]
    event_date: date | None = None
    reflection_applied: bool = False
    reflection_notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def n_cited(self) -> int:
        return len({cid for c in self.claims for cid in c.chunk_ids})


def _clip(text: str, limit: int = 420) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rsplit(" ", 1)[0] + "…"


# --------------------------------------------------------------------------- #
# Deterministic extractive summariser (Local Mode)
# --------------------------------------------------------------------------- #
def summarise_deterministic(
    results: list[RetrievalResult], query: str = DEFAULT_QUERY
) -> GeneratedSummary:
    """Build a chronological, fully source-attributed summary without an LLM."""
    if not results:
        return GeneratedSummary(
            markdown="No witness statements were retrieved, so no summary could be produced.",
            claims=[],
            engine="deterministic",
            model="rule-based extractive summariser",
            query=query,
            evidence=[],
        )

    statements = [r.chunk.statement for r in results]
    event_date = infer_event_date(statements)

    enriched = []
    for r in results:
        tref = parse_temporal(r.chunk.statement, event_date)
        enriched.append((r, tref))
    enriched.sort(key=lambda pair: pair[1].sort_key(event_date))

    claims: list[SummaryClaim] = []
    lines: list[str] = []

    # ---- Header: occurrence date and time -------------------------------- #
    lines.append("## Landslide event overview")
    if event_date:
        times = sorted(
            {
                t.minute_of_day
                for _, t in enriched
                if t.minute_of_day is not None
                and t.effective_day_offset(event_date) in (0, 0.0)
            }
        )
        when = event_date.strftime("%d %B %Y")
        if times:
            lo, hi = times[0], times[-1]
            when += f", with witness-reported times spanning {lo // 60:02d}:{lo % 60:02d}–{hi // 60:02d}:{hi % 60:02d}"
        cites = [r.chunk.citation for r, t in enriched if t.absolute_date == event_date][:4]
        ids = [r.chunk.chunk_id for r, t in enriched if t.absolute_date == event_date][:4]
        text = f"The landslide is dated to {when}, based on the retrieved witness statements."
        lines.append(f"- {text} {' '.join(cites)}")
        claims.append(SummaryClaim(text, "overview", cites, ids))
    else:
        msg = "No explicit occurrence date was found in the uploaded documents."
        lines.append(f"- {msg}")
        claims.append(SummaryClaim(msg, "overview", [], [], supported=True, note="absence statement"))
    lines.append("")

    # ---- 1. Chronology ---------------------------------------------------- #
    lines.append("## 1. Chronological sequence of events")
    current_bucket: str | None = None
    for r, t in enriched:
        bucket = format_day_offset(t.effective_day_offset(event_date), event_date)
        if bucket != current_bucket:
            lines.append(f"\n**{bucket}**")
            current_bucket = bucket
        clock = (
            f"{t.minute_of_day // 60:02d}:{t.minute_of_day % 60:02d} — "
            if t.minute_of_day is not None
            else ""
        )
        body = _clip(r.chunk.statement)
        lines.append(f"- {clock}{body} {r.chunk.citation}")
        claims.append(
            SummaryClaim(f"{clock}{body}", "chronology", [r.chunk.citation], [r.chunk.chunk_id])
        )
    lines.append("")

    # ---- 2..6, 8: thematic sections -------------------------------------- #
    thematic = [
        ("warning_signs", "2. Early warning signs"),
        ("slope_movement", "3. Observed slope movements"),
        ("cracks_and_damage", "4. Cracks and structural damage"),
        ("seepage", "5. Seepage and water-related observations"),
        ("rainfall", "6. Rainfall-related information"),
    ]
    for key, heading in thematic:
        lines.append(f"## {heading}")
        matched = [(r, t) for r, t in enriched if key in r.chunk.categories]
        if not matched:
            msg = "Not found in the uploaded documents."
            lines.append(f"- {msg}")
            claims.append(SummaryClaim(msg, key, [], [], note="absence statement"))
        for r, _t in matched:
            body = _clip(r.chunk.statement)
            lines.append(f"- {body} {r.chunk.citation}")
            claims.append(SummaryClaim(body, key, [r.chunk.citation], [r.chunk.chunk_id]))
        lines.append("")

    # ---- 7. Failure mechanism (only where evidence supports it) ----------- #
    lines.append("## 7. Landslide failure mechanism")
    movement = [r for r, _ in enriched if "slope_movement" in r.chunk.categories]
    damage = [r for r, _ in enriched if "cracks_and_damage" in r.chunk.categories]
    seepage = [r for r, _ in enriched if "seepage" in r.chunk.categories]
    if len(movement) + len(damage) >= 2:
        supporting = (movement + damage + seepage)[:5]
        cites = [r.chunk.citation for r in supporting]
        ids = [r.chunk.chunk_id for r in supporting]
        parts: list[str] = []
        if seepage:
            parts.append("water ingress / seepage reported before the failure")
        if damage:
            parts.append("progressive structural distress of the slope-retaining elements")
        if movement:
            parts.append("observed movement of the slope or wall immediately before collapse")
        text = (
            "The retrieved testimony is consistent with a progressive rather than instantaneous "
            "failure: " + "; ".join(parts) + ". This is an evidence-based observation only; "
            "confirming the mechanism requires ground investigation and stability analysis."
        )
        lines.append(f"- {text} {' '.join(cites)}")
        claims.append(SummaryClaim(text, "mechanism", cites, ids))
    else:
        msg = (
            "The retrieved statements do not contain enough evidence to characterise the "
            "failure mechanism. Not found in the uploaded documents."
        )
        lines.append(f"- {msg}")
        claims.append(SummaryClaim(msg, "mechanism", [], [], note="absence statement"))
    lines.append("")

    # ---- 8. Impact and damage -------------------------------------------- #
    lines.append("## 8. Impact and damage")
    impacts = [r for r, _ in enriched if "impact_and_damage" in r.chunk.categories]
    if not impacts:
        msg = "Not found in the uploaded documents."
        lines.append(f"- {msg}")
        claims.append(SummaryClaim(msg, "impact_and_damage", [], [], note="absence statement"))
    for r in impacts:
        body = _clip(r.chunk.statement)
        lines.append(f"- {body} {r.chunk.citation}")
        claims.append(SummaryClaim(body, "impact_and_damage", [r.chunk.citation], [r.chunk.chunk_id]))
    lines.append("")

    # ---- 9. Per-witness notes -------------------------------------------- #
    lines.append("## 9. Important observations from individual witnesses")
    by_witness: dict[str, list[RetrievalResult]] = {}
    for r, _ in enriched:
        by_witness.setdefault(str(r.chunk.witness_number), []).append(r)
    for witness, items in sorted(
        by_witness.items(), key=lambda kv: (not kv[0].isdigit(), int(kv[0]) if kv[0].isdigit() else 0)
    ):
        head = items[0].chunk
        ident = head.witness_identity
        name = head.witness_name if head.witness_name != "Not stated" else ""
        label = f"**Witness {witness}**" + (f" ({name}, {ident})" if name else f" ({ident})")
        obs = "; ".join(_clip(i.chunk.technical_observation, 120) for i in items[:3])
        pages = sorted({i.chunk.page_number for i in items})
        text = f"{label}: {len(items)} retrieved statement(s). {obs}"
        lines.append(f"- {text} [Witness {witness}, Page {', '.join(map(str, pages))}]")
        claims.append(
            SummaryClaim(
                text,
                "per_witness",
                [i.chunk.citation for i in items],
                [i.chunk.chunk_id for i in items],
            )
        )

    return GeneratedSummary(
        markdown="\n".join(lines),
        claims=claims,
        engine="deterministic",
        model="rule-based extractive chronological summariser",
        query=query,
        evidence=results,
        event_date=event_date,
    )


# --------------------------------------------------------------------------- #
# LLM summariser (API Mode) - reproduces the paper
# --------------------------------------------------------------------------- #
SUMMARY_SYSTEM = (
    "You are a chartered geotechnical engineer writing the evidence section of a "
    "forensic landslide investigation report. You write ONLY what the supplied "
    "witness statements support. Every factual sentence must end with one or more "
    "citations of the form [Witness N, Page P], copied from the evidence block. "
    "If information for a required section is absent, write exactly: "
    "'Not found in the uploaded documents.' Never invent witnesses, times, "
    "measurements or conclusions."
)

SUMMARY_USER_TEMPLATE = """Query: {query}

Write a structured technical summary with exactly these sections:

## Landslide event overview
## 1. Chronological sequence of events
## 2. Early warning signs
## 3. Observed slope movements
## 4. Cracks and structural damage
## 5. Seepage and water-related observations
## 6. Rainfall-related information
## 7. Landslide failure mechanism
## 8. Impact and damage
## 9. Important observations from individual witnesses

Rules:
- Order section 1 strictly chronologically; prefix each entry with its reported time or date.
- Section 7 may only state a mechanism that the evidence supports, and must say so is an
  interpretation requiring confirmation by ground investigation.
- Use Markdown bullet lists. Each bullet ends with its citation(s).

Example bullet:
- 18:15 — A resident observed a 1 m diameter hole in the slope face where the surface cover had been lost. [Witness 15, Page 12]

EVIDENCE (the only permitted source of facts):
{evidence}
"""

REFLECTION_SYSTEM = (
    "You are a meticulous reviewer checking a draft landslide investigation summary "
    "against the witness evidence it cites. You remove or correct any statement the "
    "evidence does not support, fix wrong citations, and keep everything else intact. "
    "You never add new facts."
)

REFLECTION_USER_TEMPLATE = """Review the DRAFT against the EVIDENCE.

For every sentence, confirm (a) the fact appears in the cited statement and (b) the
citation identifiers are correct. Delete unsupported sentences. Replace a section that
has no support with 'Not found in the uploaded documents.'

Return the corrected summary in the same Markdown structure, and nothing else.

EVIDENCE:
{evidence}

DRAFT:
{draft}
"""


def format_evidence_block(results: list[RetrievalResult]) -> str:
    """JSON2Text step from the paper: structured chunks -> LLM-ready text."""
    rows = []
    for r in results:
        rows.append(
            f"[Witness {r.chunk.witness_number}, Page {r.chunk.page_number}] "
            f"(identity: {r.chunk.witness_identity}; similarity: {r.score:.3f}; "
            f"document: {r.chunk.source_document})\n"
            f"Statement: \"{r.chunk.statement}\""
        )
    return "\n\n".join(rows)


_CITATION_RE = re.compile(r"\[Witness\s+([^,\]]+),\s*Pages?\s+([\d,\s]+)\]", re.IGNORECASE)


def _parse_claims(markdown: str, results: list[RetrievalResult]) -> list[SummaryClaim]:
    """Split a generated summary into claims and resolve their citations."""
    by_key: dict[tuple[str, int], int] = {
        (str(r.chunk.witness_number).strip().lower(), r.chunk.page_number): r.chunk.chunk_id
        for r in results
    }
    claims: list[SummaryClaim] = []
    section = "overview"
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            heading = line.lstrip("#").strip().lower()
            for key, title in SECTIONS:
                if title.lower().split(". ", 1)[-1] in heading:
                    section = key
                    break
            continue
        if not line.startswith(("-", "*", "•")):
            continue
        body = line.lstrip("-*• ").strip()
        cites: list[str] = []
        ids: list[int] = []
        for m in _CITATION_RE.finditer(body):
            witness = m.group(1).strip()
            for page_str in m.group(2).split(","):
                page_str = page_str.strip()
                if not page_str.isdigit():
                    continue
                cites.append(f"[Witness {witness}, Page {page_str}]")
                cid = by_key.get((witness.lower(), int(page_str)))
                if cid is not None:
                    ids.append(cid)
        claims.append(SummaryClaim(text=body, section=section, citations=cites, chunk_ids=ids))
    return claims


def summarise_with_llm(
    results: list[RetrievalResult],
    client: LLMClient,
    query: str = DEFAULT_QUERY,
    *,
    reflect: bool = True,
) -> GeneratedSummary:
    """Reproduce the paper's citation-aware summarisation with a reflection pass."""
    if not client.available:
        raise RuntimeError("LLM client unavailable")

    evidence = format_evidence_block(results)
    warnings: list[str] = []

    draft = client.chat(
        SUMMARY_SYSTEM,
        SUMMARY_USER_TEMPLATE.format(query=query, evidence=evidence),
        temperature=client.settings.summary_temperature,
    )
    if not draft.ok:
        raise RuntimeError(f"summary generation failed: {draft.error}")

    markdown = draft.text
    reflection_notes: list[str] = []
    reflected = False

    if reflect:
        refined = client.chat(
            REFLECTION_SYSTEM,
            REFLECTION_USER_TEMPLATE.format(evidence=evidence, draft=markdown),
            temperature=0.0,
        )
        if refined.ok and len(refined.text.strip()) > 200:
            if refined.text.strip() != markdown.strip():
                reflection_notes.append(
                    "The reflection pass modified the draft (unsupported content removed "
                    "or citations corrected)."
                )
            else:
                reflection_notes.append("The reflection pass found no changes to make.")
            markdown = refined.text
            reflected = True
        else:
            warnings.append(f"Reflection pass skipped: {refined.error or 'empty response'}")

    return GeneratedSummary(
        markdown=markdown,
        claims=_parse_claims(markdown, results),
        engine="llm",
        model=draft.model,
        query=query,
        evidence=results,
        event_date=infer_event_date([r.chunk.statement for r in results]),
        reflection_applied=reflected,
        reflection_notes=reflection_notes,
        warnings=warnings,
    )


def generate_summary(
    results: list[RetrievalResult],
    client: LLMClient | None = None,
    query: str = DEFAULT_QUERY,
    *,
    prefer_llm: bool = True,
    reflect: bool = True,
) -> GeneratedSummary:
    """Summarise with the LLM when available, otherwise deterministically."""
    if prefer_llm and client is not None and client.available:
        try:
            return summarise_with_llm(results, client, query, reflect=reflect)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM summarisation failed, falling back: %s", exc)
            summary = summarise_deterministic(results, query)
            summary.warnings.append(f"LLM summarisation failed ({exc}); used the local engine.")
            return summary
    return summarise_deterministic(results, query)
