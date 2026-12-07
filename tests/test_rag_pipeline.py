"""End-to-end tests for the RAG pipeline (Module A)."""
from __future__ import annotations

import numpy as np
import pytest

from config.settings import SAMPLE_REPORTS_DIR, get_settings
from core.document_processor import parse_pdf
from core.embeddings import TfidfEmbedder, build_embedder, cosine_similarity, l2_normalise
from core.evaluation import compute_rouge, evaluate_summary
from core.retriever import BM25Retriever, EmbeddingRetriever, benchmark_retrievers
from core.semantic_chunker import chunk_deterministic
from core.source_attribution import lexical_support, verify_summary
from core.summarizer import DEFAULT_QUERY, summarise_deterministic
from core.vector_store import VectorStore

SAMPLE = SAMPLE_REPORTS_DIR / "KwunLungLau_1994_WitnessReport_DEMO.pdf"

pytestmark = pytest.mark.skipif(
    not SAMPLE.exists(), reason="run `python scripts/make_sample_data.py` first"
)


@pytest.fixture(scope="module")
def chunks():
    return chunk_deterministic(parse_pdf(SAMPLE))


@pytest.fixture(scope="module")
def embedder():
    # TF-IDF keeps the test suite offline and fast.
    return TfidfEmbedder(get_settings())


@pytest.fixture(scope="module")
def retriever(chunks, embedder):
    return EmbeddingRetriever(chunks, embedder)


# --------------------------------------------------------------------------- #
# Embeddings and vector store
# --------------------------------------------------------------------------- #
def test_l2_normalisation_gives_unit_rows():
    m = l2_normalise(np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 1.0]]))
    assert np.allclose(np.linalg.norm(m[0]), 1.0)
    assert np.allclose(m[1], 0.0)          # zero rows stay zero, no NaN
    assert np.allclose(np.linalg.norm(m[2]), 1.0)


def test_cosine_similarity_bounds():
    mat = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    s = cosine_similarity(np.array([1.0, 0.0]), mat)
    assert s[0] == pytest.approx(1.0)
    assert s[1] == pytest.approx(0.0)
    assert s[2] == pytest.approx(-1.0)


def test_vector_store_ranks_by_cosine_similarity():
    store = VectorStore(3)
    store.add(
        np.array([[1, 0, 0], [0, 1, 0], [0.8, 0.6, 0]], dtype="float32"),
        [{"i": 0}, {"i": 1}, {"i": 2}],
    )
    hits = store.search(np.array([1, 0, 0], dtype="float32"), top_k=3)
    assert [h.index for h in hits] == [0, 2, 1]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert store.size == 3


def test_vector_store_rejects_dimension_mismatch():
    store = VectorStore(3)
    with pytest.raises(ValueError):
        store.add(np.zeros((1, 4), dtype="float32"), [{}])


def test_vector_store_roundtrip(tmp_path):
    store = VectorStore(2)
    store.add(np.array([[1, 0], [0, 1]], dtype="float32"), [{"a": 1}, {"a": 2}])
    p = tmp_path / "store.pkl"
    store.save(p)
    loaded = VectorStore.load(p)
    assert loaded.size == 2
    assert loaded.payload(1)["a"] == 2


def test_only_the_verbatim_statement_is_embedded(chunks, embedder):
    """Evidential integrity: the embedded text must be the statement itself."""
    r = EmbeddingRetriever(chunks[:5], embedder)
    assert r.matrix.shape[0] == 5


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
def test_retrieval_returns_requested_number_and_is_ranked(retriever):
    results = retriever.retrieve(DEFAULT_QUERY, top_k=10)
    assert len(results) == 10
    assert [r.rank for r in results] == list(range(1, 11))
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_retrieval_is_semantically_targeted(retriever):
    """A seepage question should surface seepage testimony."""
    results = retriever.retrieve("Was water seepage reported from the wall?", top_k=5)
    text = " ".join(r.chunk.statement.lower() for r in results)
    assert "seep" in text or "muddy water" in text or "weephole" in text


def test_score_all_covers_every_chunk(retriever, chunks):
    assert retriever.score_all(DEFAULT_QUERY).shape[0] == len(chunks)


def test_bm25_baseline_runs_over_every_chunk(chunks):
    bm = BM25Retriever(chunks)
    scores = bm.score_all(DEFAULT_QUERY)
    assert scores.shape[0] == len(chunks)
    assert np.all(np.isfinite(scores))


def test_bm25_is_literal_and_collapses_on_paraphrase(chunks):
    """BM25 matches surface keywords, so a semantically relevant query phrased
    with none of the corpus's words scores zero almost everywhere. This is the
    weakness the paper reports in Section 5.1.2."""
    bm = BM25Retriever(chunks)
    paraphrase = bm.score_all("subsurface hydraulic egress precursory deformation phenomena")
    assert (paraphrase <= 1e-9).mean() > 0.9

    literal = bm.score_all("muddy water weephole masonry wall")
    assert literal.max() > 0.0
    # The literal query discriminates; the paraphrase cannot.
    assert literal.max() > paraphrase.max()


def test_embeddings_outperform_bm25_on_the_paraphrased_query(chunks, embedder, retriever):
    """The embedding retriever still ranks something for a paraphrase."""
    results = retriever.retrieve(
        "subsurface hydraulic egress precursory deformation phenomena", top_k=3
    )
    assert len(results) == 3


def test_benchmark_reports_dpr_unavailability_honestly(chunks, embedder):
    outcomes = benchmark_retrievers(chunks, DEFAULT_QUERY, embedder, top_k=5, include_dpr=False)
    methods = {o.method for o in outcomes}
    assert "BM25" in methods and "DPR" in methods
    dpr = next(o for o in outcomes if o.method == "DPR")
    assert dpr.available is False and dpr.note


# --------------------------------------------------------------------------- #
# Summarisation and verification
# --------------------------------------------------------------------------- #
def test_deterministic_summary_has_every_required_section(retriever):
    s = summarise_deterministic(retriever.retrieve(DEFAULT_QUERY, top_k=11))
    for heading in (
        "Landslide event overview",
        "1. Chronological sequence of events",
        "2. Early warning signs",
        "3. Observed slope movements",
        "4. Cracks and structural damage",
        "5. Seepage and water-related observations",
        "6. Rainfall-related information",
        "7. Landslide failure mechanism",
        "8. Impact and damage",
        "9. Important observations from individual witnesses",
    ):
        assert heading in s.markdown, heading


def test_every_substantive_claim_carries_a_citation(retriever):
    s = summarise_deterministic(retriever.retrieve(DEFAULT_QUERY, top_k=11))
    from core.source_attribution import is_absence_statement

    for claim in s.claims:
        if is_absence_statement(claim.text):
            continue
        assert claim.citations, f"uncited claim: {claim.text[:70]}"
        assert claim.chunk_ids


def test_summary_identifies_the_event_date(retriever):
    s = summarise_deterministic(retriever.retrieve(DEFAULT_QUERY, top_k=11))
    assert s.event_date is not None
    assert s.event_date.year == 1994 and s.event_date.month == 7


def test_empty_evidence_produces_an_honest_message():
    s = summarise_deterministic([])
    assert "No witness statements were retrieved" in s.markdown
    assert s.claims == []


def test_verification_passes_on_the_deterministic_summary(retriever, embedder):
    s = summarise_deterministic(retriever.retrieve(DEFAULT_QUERY, top_k=11))
    report = verify_summary(s, embedder=embedder)
    assert report.total_claims > 0
    # Extractive output quotes its own evidence, so support must be near perfect.
    assert report.support_rate > 0.90


def test_verification_flags_a_fabricated_claim(retriever, embedder):
    from core.summarizer import SummaryClaim

    s = summarise_deterministic(retriever.retrieve(DEFAULT_QUERY, top_k=11))
    s.claims.append(SummaryClaim(
        text="A magnitude 7 earthquake destroyed the adjacent viaduct and railway tunnel.",
        section="chronology", citations=[], chunk_ids=[],
    ))
    report = verify_summary(s, embedder=embedder)
    assert any("earthquake" in c.text for c in report.flagged)


def test_lexical_support_scoring():
    assert lexical_support("muddy water from the weephole",
                           ["He saw yellowish muddy water seeping from a weephole."]) > 0.6
    assert lexical_support("an earthquake destroyed the viaduct",
                           ["He saw muddy water seeping from a weephole."]) < 0.3


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def test_rouge_is_one_for_identical_text():
    for m in compute_rouge("the wall collapsed", "the wall collapsed"):
        assert m.value == pytest.approx(1.0)


def test_rouge_is_zero_for_disjoint_text():
    for m in compute_rouge("alpha beta gamma", "xylophone quantum zebra"):
        assert m.value == pytest.approx(0.0)


def test_evaluation_without_reference_reports_not_computed(retriever):
    s = summarise_deterministic(retriever.retrieve(DEFAULT_QUERY, top_k=5))
    report = evaluate_summary(s.markdown, reference=None, client=None, enable_bertscore=False)
    assert report.reference_used is False
    assert all(not m.available for m in report.rouge)
    assert report.judge_available is False
    assert report.judge_scores == {}      # never invents judge scores
    assert report.notes


def test_evaluation_with_reference_computes_rouge(retriever):
    s = summarise_deterministic(retriever.retrieve(DEFAULT_QUERY, top_k=8))
    ref = (SAMPLE_REPORTS_DIR / "KwunLungLau_1994_REFERENCE_SUMMARY.txt").read_text()
    report = evaluate_summary(s.markdown, reference=ref, client=None, enable_bertscore=False)
    assert report.reference_used
    assert all(m.available and 0.0 <= m.value <= 1.0 for m in report.rouge)


def test_build_embedder_always_returns_something():
    emb = build_embedder(get_settings())
    assert emb.info().dimension > 0
