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


def _level(score: int) -> str:
    if score >= HIGH_THRESHOLD:
        return "High"
    if score >= MEDIUM_THRESHOLD:
        return "Medium"
    return "Low"


def calculate_evidence_confidence(
    scored_documents: Iterable[tuple[Any, float]],
    query_strengths: Iterable[float] | None = None,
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

    query_values = list(query_strengths or [])
    query_coverage = (
        sum(1 for value in query_values if value >= STRONG_STRENGTH_THRESHOLD) / len(query_values)
        if query_values else 1.0
    )
    evidence_coverage *= query_coverage

    score = round(100 * (
        RETRIEVAL_WEIGHT * retrieval_strength
        + COVERAGE_WEIGHT * evidence_coverage
        + SOURCE_SUPPORT_WEIGHT * source_support
    ))
    score = max(0, min(100, score))
    level = _level(score)
    reason = (
        f"{strong_count} strong chunk(s) across {len(unique_sources)} source document(s); "
        f"retrieval strength is {retrieval_strength:.2f}."
    )
    if query_values and query_coverage < 1.0:
        reason += " Some expanded question aspects had weaker evidence."

    return {
        "score": score,
        "level": level,
        "retrieval_strength": round(retrieval_strength, 3),
        "evidence_coverage": round(evidence_coverage, 3),
        "source_support": round(source_support, 3),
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
