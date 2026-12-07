"""Verification of generated claims against the retrieved evidence.

The paper's reflection phase (Section 3.1.2) revisits the first draft with the
retrieved context so the final output stays faithful to the testimony. This
module adds a *deterministic, auditable* check on top of that: for every claim
in the generated summary it measures how much of the claim is actually carried
by the statements it cites.

Two independent signals are combined:

* **Lexical support** - token-level containment of the claim's content words in
  the cited statements (robust, no model needed).
* **Semantic support** - cosine similarity between the claim and its cited
  statements using the configured embedding model (optional).

A claim is flagged unsupported when it cites nothing, cites a chunk that is not
in the evidence set, or scores below the threshold on both signals.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from core.embeddings import BaseEmbedder, cosine_similarity
from core.summarizer import GeneratedSummary, SummaryClaim

_WORD_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "by",
    "for", "with", "from", "as", "is", "was", "were", "are", "be", "been",
    "that", "this", "it", "he", "she", "they", "his", "her", "their", "had",
    "has", "have", "about", "into", "than", "then", "there", "which", "who",
    "when", "while", "also", "not", "no", "so", "such", "some", "any", "did",
    "witness", "page", "statement", "reported", "observed",
}

# Phrases that legitimately assert the absence of evidence.
ABSENCE_MARKERS = (
    "not found in the uploaded documents",
    "no information",
    "not stated",
    "no explicit",
    "not contain enough evidence",
)


@dataclass
class VerificationReport:
    total_claims: int
    supported: int
    unsupported: int
    absence_statements: int
    mean_support: float
    threshold: float
    method: str
    flagged: list[SummaryClaim]

    @property
    def support_rate(self) -> float:
        checkable = self.total_claims - self.absence_statements
        return (self.supported / checkable) if checkable else 1.0


def content_tokens(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in STOPWORDS and len(w) > 2}


def lexical_support(claim_text: str, evidence_texts: list[str]) -> float:
    """Fraction of the claim's content words present in the cited evidence."""
    claim_tokens = content_tokens(re.sub(r"\[Witness[^\]]*\]", "", claim_text))
    if not claim_tokens:
        return 1.0
    evidence_tokens: set[str] = set()
    for t in evidence_texts:
        evidence_tokens |= content_tokens(t)
    return len(claim_tokens & evidence_tokens) / len(claim_tokens)


def is_absence_statement(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in ABSENCE_MARKERS)


def verify_summary(
    summary: GeneratedSummary,
    *,
    embedder: BaseEmbedder | None = None,
    threshold: float = 0.45,
) -> VerificationReport:
    """Check every claim in ``summary`` against the statements it cites."""
    evidence_by_id = {r.chunk.chunk_id: r.chunk for r in summary.evidence}

    supported = 0
    unsupported = 0
    absence = 0
    flagged: list[SummaryClaim] = []
    scores: list[float] = []

    use_semantic = embedder is not None

    for claim in summary.claims:
        if is_absence_statement(claim.text):
            claim.supported = True
            claim.support_score = 1.0
            claim.note = "Explicit absence statement (permitted)."
            absence += 1
            continue

        cited = [evidence_by_id[cid] for cid in claim.chunk_ids if cid in evidence_by_id]

        if not cited:
            claim.supported = False
            claim.support_score = 0.0
            claim.note = (
                "No resolvable citation: this sentence is not traceable to a retrieved statement."
                if claim.citations
                else "No citation given."
            )
            unsupported += 1
            flagged.append(claim)
            scores.append(0.0)
            continue

        texts = [c.statement + " " + c.technical_observation for c in cited]
        lex = lexical_support(claim.text, texts)

        sem = 0.0
        if use_semantic:
            try:
                qv = embedder.embed_query(re.sub(r"\[Witness[^\]]*\]", "", claim.text))
                mat = embedder.embed(texts)
                sem = float(np.max(cosine_similarity(qv, mat)))
            except Exception:  # noqa: BLE001
                sem = 0.0

        score = max(lex, sem)
        claim.support_score = score
        scores.append(score)
        if score >= threshold:
            claim.supported = True
            claim.note = f"Lexical {lex:.2f}" + (f" / semantic {sem:.2f}" if use_semantic else "")
            supported += 1
        else:
            claim.supported = False
            claim.note = (
                f"Weak support (lexical {lex:.2f}"
                + (f", semantic {sem:.2f}" if use_semantic else "")
                + "). Review before including in the report."
            )
            unsupported += 1
            flagged.append(claim)

    return VerificationReport(
        total_claims=len(summary.claims),
        supported=supported,
        unsupported=unsupported,
        absence_statements=absence,
        mean_support=float(np.mean(scores)) if scores else 1.0,
        threshold=threshold,
        method="lexical containment" + (" + embedding cosine similarity" if use_semantic else ""),
        flagged=flagged,
    )


def strip_unsupported(summary: GeneratedSummary, report: VerificationReport) -> str:
    """Return the summary Markdown with flagged claims annotated for the engineer."""
    flagged_texts = {c.text for c in report.flagged}
    out: list[str] = []
    for raw in summary.markdown.splitlines():
        body = raw.strip().lstrip("-*• ").strip()
        if body and body in flagged_texts:
            out.append(raw + "  \n  > ⚠️ **Unverified against retrieved evidence — review required.**")
        else:
            out.append(raw)
    return "\n".join(out)
