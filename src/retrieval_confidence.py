"""Explainable, retrieval-derived Evidence Confidence heuristics.

This is not answer accuracy or a probability of correctness. It is a bounded
signal describing how strong and diverse the retrieved evidence appears.
"""

from __future__ import annotations

from typing import Any, Iterable
import re


RETRIEVAL_WEIGHT = 0.55
COVERAGE_WEIGHT = 0.25
SOURCE_SUPPORT_WEIGHT = 0.20
HIGH_THRESHOLD = 75
MEDIUM_THRESHOLD = 50
STRONG_STRENGTH_THRESHOLD = 0.45
_STOP_WORDS = {
    "the", "a", "an", "of", "in", "on", "for", "to", "is", "are", "what",
    "how", "many", "much", "number", "please", "give", "tell", "me",
}


def _distance_strength(distance: float) -> float:
    """Normalize L2 distance deterministically; lower distance means stronger match."""
    try:
        value = max(0.0, float(distance))
    except (TypeError, ValueError):
        return 0.0
    # L2 distance is not a probability and may not be bounded; this monotonic
    # transform stays in [0, 1] without presenting it as calibrated certainty.
    return max(0.0, min(1.0, 1.0 / (1.0 + value)))


def _source_key(document: Any) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return str(metadata.get("filename") or metadata.get("source") or "unknown source")


def _direct_evidence_support(question: str | None, document: Any) -> float:
    """Measure whether a retrieved document directly supports the question."""
    if not question:
        return 0.0
    metadata = getattr(document, "metadata", {}) or {}
    text = str(getattr(document, "page_content", "") or "").casefold()
    query = str(question).casefold()
    terms = {
        term for term in re.findall(r"[a-z][a-z-]+", query)
        if term not in _STOP_WORDS and len(term) >= 4
    }
    matched = sum(1 for term in terms if term in text)
    lexical_support = matched / len(terms) if terms else 0.0

    # Numerical questions require a numerical value in the supporting passage.
    numerical_support = 1.0 if any(marker in query for marker in ("number", "how many", "how much", "percentage", "amount")) and re.search(r"\d", text) else 0.0
    accreditation_support = 1.0 if "accredit" in query and "institut" in query and re.search(r"(?:naac|nba)[-\s]?accredit", text) and "institut" in text else 0.0

    department = str(metadata.get("department") or "").casefold().replace("&", "and")
    department_support = 1.0 if "hte" in query and "higher" in department and "technical" in department else 0.0
    source = str(metadata.get("source") or "").casefold()
    trusted_source = 1.0 if source in {"github", "manual_sample_file"} or metadata.get("github_path") else 0.0

    return max(
        lexical_support,
        accreditation_support,
        min(1.0, 0.45 * numerical_support + 0.35 * department_support + 0.20 * trusted_source),
    )


def _level(score: int) -> str:
    if score >= HIGH_THRESHOLD:
        return "High"
    if score >= MEDIUM_THRESHOLD:
        return "Medium"
    return "Low"


def calculate_evidence_confidence(
    scored_documents: Iterable[tuple[Any, float]],
    query_strengths: Iterable[float] | None = None,
    question: str | None = None,
) -> dict[str, Any]:
    """Return retrieval/evidence signals and a user-facing confidence level."""
    scored = list(scored_documents)
    if not scored:
        return {
            "score": 0,
            "level": "Low",
            "retrieval_strength": 0.0,
            "evidence_coverage": 0.0,
            "source_support": 0.0,
            "retrieved_chunks": 0,
            "unique_sources": 0,
            "score_type": "L2 distance (lower is better)",
            "reason": "No scored retrieval evidence was available.",
        }

    strengths = [_distance_strength(distance) for _, distance in scored]
    ranked_strengths = sorted(strengths, reverse=True)
    retrieval_strength = sum(value * weight for value, weight in zip(ranked_strengths[:3], (0.6, 0.3, 0.1)))
    if len(ranked_strengths) == 1:
        retrieval_strength = ranked_strengths[0]

    strong_documents = [document for document, _ in scored if _distance_strength(_) >= STRONG_STRENGTH_THRESHOLD]
    unique_sources = {_source_key(document) for document in strong_documents}
    strong_count = len(strong_documents)
    # Coverage is based on distinct source documents, so overlapping chunks
    # from one document cannot masquerade as independent confirmation.
    evidence_coverage = min(1.0, len(unique_sources) / 3.0)

    # One strong source is useful, but additional independent sources add
    # support. Duplicate overlapping chunks from one source do not multiply it.
    source_support = 0.65 + 0.35 * min(1.0, len(unique_sources) / 3.0) if unique_sources else 0.0
    direct_support = max(
        (_direct_evidence_support(question, document) for document, _ in scored),
        default=0.0,
    )
    metadata_support = max(
        (1.0 if "hte" in str(question or "").casefold() and "higher" in str((getattr(document, "metadata", {}) or {}).get("department") or "").casefold() and "technical" in str((getattr(document, "metadata", {}) or {}).get("department") or "").casefold() else 0.0 for document, _ in scored),
        default=0.0,
    )
    trusted_support = max(
        (1.0 if str((getattr(document, "metadata", {}) or {}).get("source") or "").casefold() in {"github", "manual_sample_file"} or (getattr(document, "metadata", {}) or {}).get("github_path") else 0.0 for document, _ in scored),
        default=0.0,
    )

    query_values = list(query_strengths or [])
    query_coverage = (
        sum(1 for value in query_values if value >= STRONG_STRENGTH_THRESHOLD) / len(query_values)
        if query_values else 1.0
    )
    evidence_coverage *= query_coverage

    # Direct answer support is intentionally the dominant signal: one document
    # can be highly reliable when it explicitly answers a focused question.
    score = round(100 * (
        0.15 * retrieval_strength
        + 0.05 * evidence_coverage
        + 0.05 * source_support
        + 0.56 * direct_support
        + 0.10 * metadata_support
        + 0.10 * trusted_support
    ))
    score = max(0, min(100, score))
    level = _level(score)
    reason = (
        f"{strong_count} strong chunk(s) across {len(unique_sources)} source document(s); "
        f"retrieval strength is {retrieval_strength:.2f}; direct answer support is {direct_support:.2f}."
    )
    if query_values and query_coverage < 1.0:
        reason += " Some expanded question aspects had weaker evidence."

    return {
        "score": score,
        "level": level,
        "retrieval_strength": round(retrieval_strength, 3),
        "evidence_coverage": round(evidence_coverage, 3),
        "source_support": round(source_support, 3),
        "direct_answer_support": round(direct_support, 3),
        "metadata_support": round(metadata_support, 3),
        "trusted_source_support": round(trusted_support, 3),
        "retrieved_chunks": len(scored),
        "unique_sources": len(unique_sources),
        "score_type": "L2 distance (lower is better)",
        "reason": reason,
    }


def assess_answer_support(answer: str, confidence: dict[str, Any] | None) -> dict[str, Any]:
    """Annotate retrieval confidence without pretending it measures answer accuracy.

    The answer text is only used for a conservative insufficient-evidence
    presentation rule. It does not create a probability or override the
    grounded answer.
    """
    result = dict(confidence or {})
    text = re.sub(r"\s+", " ", str(answer or "")).strip().casefold()
    insufficient_signals = (
        "could not find sufficient information",
        "no sufficient information",
        "i do not know based on the files",
        "no specific gr",
        "sufficient information was not found",
        "पुरेशी माहिती सापडली नाही",
        "पुरेशी माहिती उपलब्ध नाही",
        "माहिती आढळली नाही",
    )
    insufficient = any(signal in text for signal in insufficient_signals)
    result["answer_support"] = "Insufficient Evidence" if insufficient else "Evidence Present"
    result["answer_support_reason"] = (
        "The generated response explicitly reported that the retrieved context was insufficient."
        if insufficient else
        "The generated response did not trigger the conservative insufficient-evidence rule."
    )
    if insufficient:
        result["reason"] = (result.get("reason", "") + " Answer support is insufficient; retrieval relevance is shown separately.").strip()
    return result
