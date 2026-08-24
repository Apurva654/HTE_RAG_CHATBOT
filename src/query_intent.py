"""Small, deterministic intent layer for post-retrieval reasoning.

This is deliberately rule-based: it adds no model, embeddings, or external
dependency to the existing RAG pipeline.  NORMAL_QA is the safe fallback.
"""

from __future__ import annotations

import re
from typing import Iterable

INTENTS = {
    "NORMAL_QA", "COMPARISON", "SUMMARY", "ELIGIBILITY", "BENEFITS",
    "NUMERICAL", "BUDGET", "TIMELINE", "CHANGE_DETECTION",
    "DEPARTMENT_OVERVIEW", "DOCUMENT_LOOKUP",
}

_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("CHANGE_DETECTION", ("what changed", "changes between", "changed between", "difference between", "काय बदल", "बदल झाले")),
    ("COMPARISON", ("compare", "comparison", "versus", " vs ", "differentiate", "तुलना", "तुलनात्मक", "फरक")),
    ("TIMELINE", ("how did", "evolve", "evolution", "over the years", "chronolog", "timeline", "कसा विकसित", "कालानुक्रम")),
    ("BUDGET", ("budget", "allocation", "expenditure", "allocated", "funding", "financial provision", "अर्थसंकल्प", "निधी", "वाटप")),
    ("NUMERICAL", ("how much", "how many", "percentage", "percent", "amount", "number of", "किती", "टक्के", "रक्कम")),
    ("ELIGIBILITY", ("eligible", "eligibility", "who can", "qualify", "पात्र", "पात्रता", "कोणाला")),
    ("BENEFITS", ("benefit", "benefits", "assistance", "support available", "लाभ", "फायदे", "सहाय्य")),
    ("DEPARTMENT_OVERVIEW", ("department overview", "all schemes", "what does the department", "विभागाचा आढावा")),
    ("DOCUMENT_LOOKUP", ("which gr", "find the gr", "locate the gr", "gr number", "शासन निर्णय क्रमांक")),
    ("SUMMARY", ("summarize", "summary", "briefly explain", "सारांश", "थोडक्यात")),
)


def _department(question: str, available_departments: Iterable[str]) -> str | None:
    lowered = question.casefold()
    for value in available_departments:
        label = str(value).strip()
        if label and label.casefold() in lowered:
            return label
        # Match common HTE shorthand without making up a department name.
        if label and "higher" in label.casefold() and "technical" in label.casefold() and "hte" in lowered:
            return label
    return None


def classify_query(question: str, available_departments: Iterable[str] = ()) -> dict[str, object]:
    """Return a lightweight intent/entity description for one user query."""
    text = str(question or "").strip()
    lowered = text.casefold()
    intent = "NORMAL_QA"
    confidence = 0.35
    for candidate, markers in _RULES:
        if any(marker in lowered for marker in markers):
            intent = candidate
            confidence = 0.9 if candidate in {"COMPARISON", "CHANGE_DETECTION", "TIMELINE"} else 0.8
            break

    years = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", text)
    entities = list(dict.fromkeys(years))
    department = _department(text, available_departments)
    topic = None
    if department:
        topic_text = re.sub(re.escape(department), "", text, flags=re.IGNORECASE).strip(" ,:-")
        topic = topic_text or None
    date_range = f"{years[0]}-{years[-1]}" if len(years) >= 2 else (years[0] if years else None)

    return {
        "intent": intent if confidence >= 0.5 else "NORMAL_QA",
        "confidence": confidence,
        "entities": entities,
        "department": department,
        "date_range": date_range,
        "topic": topic,
    }


__all__ = ["INTENTS", "classify_query"]
