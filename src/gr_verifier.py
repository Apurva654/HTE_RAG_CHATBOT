"""Optional, fail-safe verification of GR documents against the official portal.

This module deliberately does not treat GitHub presence or SHA as proof of
authenticity.  The official portal currently requires a CAPTCHA, so the
default live adapter returns an unavailable result rather than attempting to
automate or bypass that control.  A future legitimate machine-readable
adapter can be passed to :func:`verify_gr`.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import socket
import unicodedata
from urllib.parse import urlparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from functools import lru_cache

OFFICIAL_GR_PORTAL = "https://gr.maharashtra.gov.in/1145/Government-Resolutions"
STATUSES = {
    "VERIFIED", "UNVERIFIED", "MISMATCH", "VERIFICATION_UNAVAILABLE",
    "VERIFICATION_UNAVAILABLE_OFFLINE", "VERIFICATION_UNAVAILABLE_OFFICIAL_LOOKUP",
    "VERIFICATION_ERROR", "HUMAN_VERIFICATION_REQUIRED", "STALE_VERIFICATION",
}
DB_PATH = Path(__file__).resolve().parent.parent / "gr_saarthi.sqlite3"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_gr_identity(metadata: dict[str, Any] | None) -> dict[str, str]:
    """Normalize repository filenames without treating them as proof.

    ``*.pdf.en.txt`` files are extracted text companions of the original PDF.
    The numeric stem is retained only as a candidate identifier; an official
    match is still required before it can influence VERIFIED.
    """
    metadata = metadata or {}
    filename = str(metadata.get("filename") or "")
    companion_name = re.sub(r"\.pdf\.(?:en|mr)\.txt$", ".pdf", filename, flags=re.IGNORECASE)
    companion_name = re.sub(r"\.(?:en|mr)\.txt$", ".txt", companion_name, flags=re.IGNORECASE)
    if companion_name == filename and filename.lower().endswith(".txt"):
        companion_name = re.sub(r"\.txt$", ".pdf", filename, flags=re.IGNORECASE)
    stem = re.sub(r"\.pdf$", "", companion_name, flags=re.IGNORECASE)
    numeric_candidate = stem if re.fullmatch(r"\d+", stem) else ""
    return {
        "document_id": str(metadata.get("github_path") or metadata.get("document_id") or metadata.get("filename") or "unknown"),
        "filename": filename,
        "source_id": stem or filename,
        "original_pdf": companion_name,
        "reference_candidate": numeric_candidate,
        "document_sha": str(metadata.get("sha") or metadata.get("document_sha") or ""),
        "department": str(metadata.get("department") or ""),
        "title": str(metadata.get("title") or ""),
        "reference": str(metadata.get("reference") or metadata.get("gr_number") or ""),
        "date": str(metadata.get("date") or metadata.get("gr_date") or ""),
        "github_url": str(metadata.get("github_url") or ""),
    }


def normalize_gr_metadata(metadata: dict[str, Any] | None) -> dict[str, str]:
    """Backward-compatible alias for callers using the original name."""
    return normalize_gr_identity(metadata)


def _norm(value: Any) -> str:
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    value = re.sub(r"[\s\u200b]+", " ", value)
    return re.sub(r"[\u0964\u0965,.;:|()\[\]{}]+", " ", value).strip()


def _reference_from_filename(filename: str) -> str:
    # Orgpedia filenames commonly contain the official numeric sanketank.
    matches = re.findall(r"(?<!\d)\d{12,}(?!\d)", filename or "")
    return matches[0] if matches else ""


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def ensure_verification_table() -> None:
    with _connect() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS gr_verifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL,
                filename TEXT,
                document_sha TEXT,
                verification_status TEXT NOT NULL,
                official_reference TEXT,
                official_url TEXT,
                official_department TEXT,
                official_date TEXT,
                official_title TEXT,
                matched_fields TEXT,
                mismatched_fields TEXT,
                verification_method TEXT,
                verified_at TEXT,
                last_checked_at TEXT,
                error_reason TEXT,
                UNIQUE(document_id, document_sha)
            )
        """)
        connection.execute("CREATE INDEX IF NOT EXISTS idx_gr_verifications_document ON gr_verifications(document_id)")


def get_cached_verification(document_id: str, document_sha: str) -> dict[str, Any] | None:
    ensure_verification_table()
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM gr_verifications WHERE document_id = ? AND document_sha = ? "
            "ORDER BY id DESC LIMIT 1", (document_id, document_sha)
        ).fetchone()
    if not row:
        return None
    result = dict(row)
    result["status"] = result.get("verification_status")
    for key in ("matched_fields", "mismatched_fields"):
        try:
            result[key] = json.loads(result.get(key) or "[]")
        except json.JSONDecodeError:
            result[key] = []
    identity = normalize_gr_identity(result)
    for key in ("source_id", "original_pdf", "reference_candidate", "department", "title", "date", "github_url"):
        if not result.get(key) and identity.get(key):
            result[key] = identity[key]
    result["from_cache"] = True
    return result


def save_verification_result(result: dict[str, Any]) -> dict[str, Any]:
    ensure_verification_table()
    payload = dict(result)
    payload.setdefault("last_checked_at", _now())
    payload.setdefault("verified_at", payload.get("last_checked_at"))
    with _connect() as connection:
        connection.execute("""
            INSERT INTO gr_verifications
            (document_id, filename, document_sha, verification_status,
             official_reference, official_url, official_department, official_date,
             official_title, matched_fields, mismatched_fields, verification_method,
             verified_at, last_checked_at, error_reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(document_id, document_sha) DO UPDATE SET
              verification_status=excluded.verification_status,
              official_reference=excluded.official_reference,
              official_url=excluded.official_url,
              official_department=excluded.official_department,
              official_date=excluded.official_date,
              official_title=excluded.official_title,
              matched_fields=excluded.matched_fields,
              mismatched_fields=excluded.mismatched_fields,
              verification_method=excluded.verification_method,
              verified_at=excluded.verified_at,
              last_checked_at=excluded.last_checked_at,
              error_reason=excluded.error_reason
        """, (
            payload.get("document_id"), payload.get("filename"), payload.get("document_sha"),
            payload.get("status"), payload.get("official_reference"), payload.get("official_url"),
            payload.get("official_department"), payload.get("official_date"), payload.get("official_title"),
            json.dumps(payload.get("matched_fields", [])), json.dumps(payload.get("mismatched_fields", [])),
            payload.get("verification_method"), payload.get("verified_at"), payload.get("last_checked_at"),
            payload.get("error_reason"),
        ))
    payload["from_cache"] = False
    return payload


def _stale_result(metadata: dict[str, str], cached: dict[str, Any]) -> dict[str, Any]:
    return {
        **metadata, "status": "STALE_VERIFICATION", "official_reference": cached.get("official_reference"),
        "official_url": cached.get("official_url"), "verification_method": "sha_changed",
        "verified_at": cached.get("verified_at"),
        "message": "Previous verification is stale because the document version changed.",
    }


def compare_gr_metadata(local: dict[str, Any], official: dict[str, Any]) -> tuple[list[str], list[str]]:
    matched, mismatched = [], []
    checks = (("reference", "official_reference"), ("department", "official_department"),
              ("date", "official_date"), ("title", "official_title"))
    for local_key, official_key in checks:
        left, right = _norm(local.get(local_key)), _norm(official.get(official_key))
        if left and right:
            (matched if left == right else mismatched).append(local_key)
    return matched, mismatched


def validate_official_url(value: str | None) -> str | None:
    """Accept only HTTPS URLs hosted by the official Maharashtra domain."""
    value = str(value or "").strip()
    if not value:
        return None
    parsed = urlparse(value)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme != "https" or not (hostname == "maharashtra.gov.in" or hostname.endswith(".maharashtra.gov.in")):
        raise ValueError("Official URL must use HTTPS and belong to maharashtra.gov.in.")
    return value


def complete_human_verification(metadata: dict[str, Any], official: dict[str, Any]) -> dict[str, Any]:
    """Compare human-entered official portal details and cache the result."""
    normalized = normalize_gr_metadata(metadata)
    official = {key: str(value or "").strip() for key, value in (official or {}).items()}
    official_url = validate_official_url(official.get("official_url"))
    local_for_match = dict(normalized)
    # A numeric repository stem is only a candidate, but can be confirmed by
    # the human-entered official reference and an independent local field.
    if not local_for_match.get("reference"):
        local_for_match["reference"] = local_for_match.get("reference_candidate", "")
    matched, mismatched = compare_gr_metadata(local_for_match, official)
    independent_matches = [field for field in matched if field != "reference"]
    if mismatched:
        status = "MISMATCH"
        message = "Official details conflict with the local GR metadata."
    elif "reference" in matched and independent_matches:
        status = "VERIFIED"
        message = "Official record matched through human-assisted portal verification."
    else:
        status = "UNVERIFIED"
        message = "The supplied official details were not sufficient for a conservative match."
    result = {
        **normalized,
        "status": status,
        "official_reference": official.get("official_reference", ""),
        "official_department": official.get("official_department", ""),
        "official_date": official.get("official_date", ""),
        "official_title": official.get("official_title", ""),
        "official_url": official_url,
        "matched_fields": matched,
        "mismatched_fields": mismatched,
        "verification_method": "HUMAN_ASSISTED_OFFICIAL_PORTAL",
        "verified_at": _now(),
        "message": message,
    }
    return save_verification_result(result)


def attempt_official_verification(metadata: dict[str, str], lookup: Callable[[dict[str, str]], dict[str, Any] | None] | None = None) -> dict[str, Any]:
    if lookup is None:
        return {
            "status": "HUMAN_VERIFICATION_REQUIRED",
            "verification_method": "official_portal_requires_captcha",
            "error_reason": "The official portal requires CAPTCHA; no automated lookup was attempted.",
            "message": "The official Government portal requires human CAPTCHA interaction before its GR record can be checked.",
        }
    try:
        official = lookup(metadata)
        if not official:
            return {"status": "UNVERIFIED", "verification_method": "official_lookup", "message": "No sufficient official match was found."}
        matched, mismatched = compare_gr_metadata(metadata, official)
        status = "MISMATCH" if mismatched else ("VERIFIED" if matched else "UNVERIFIED")
        return {"status": status, "verification_method": "official_lookup", "matched_fields": matched,
                "mismatched_fields": mismatched, "official_reference": official.get("official_reference"),
                "official_url": official.get("official_url"), "official_department": official.get("official_department"),
                "official_date": official.get("official_date"), "official_title": official.get("official_title"),
                "message": "Official record matched." if status == "VERIFIED" else "Official evidence was not sufficient."}
    except Exception as exc:
        return {"status": "VERIFICATION_ERROR", "verification_method": "official_lookup_error",
                "error_reason": f"{type(exc).__name__}: {exc}", "message": "Official verification could not be completed."}


@lru_cache(maxsize=1)
def _network_available(timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection(("gr.maharashtra.gov.in", 443), timeout=timeout):
            return True
    except OSError:
        return False


def verify_gr(metadata: dict[str, Any], online: bool | None = None,
              lookup: Callable[[dict[str, str]], dict[str, Any] | None] | None = None) -> dict[str, Any]:
    normalized = normalize_gr_metadata(metadata)
    cached = get_cached_verification(normalized["document_id"], normalized["document_sha"])
    if cached:
        forced_offline = online is False or os.getenv("GR_VERIFICATION_OFFLINE", "").lower() in {"1", "true", "yes"}
        if cached.get("status") == "HUMAN_VERIFICATION_REQUIRED" and forced_offline:
            return {**normalized, "status": "VERIFICATION_UNAVAILABLE_OFFLINE", "verification_method": "offline",
                    "message": "No live Government portal interaction is available while offline."}
        return cached
    ensure_verification_table()
    with _connect() as connection:
        previous = connection.execute("SELECT * FROM gr_verifications WHERE document_id = ? ORDER BY id DESC LIMIT 1",
                                      (normalized["document_id"],)).fetchone()
    if previous and previous["document_sha"] != normalized["document_sha"]:
        stale = _stale_result(normalized, dict(previous))
        if online is False or os.getenv("GR_VERIFICATION_OFFLINE", "").lower() in {"1", "true", "yes"}:
            return stale
    if online is None:
        online = _network_available()
    if online is False or os.getenv("GR_VERIFICATION_OFFLINE", "").lower() in {"1", "true", "yes"}:
        return {**normalized, "status": "VERIFICATION_UNAVAILABLE_OFFLINE", "verification_method": "offline",
                "message": "No cached official verification exists for this document version."}
    result = {**normalized, **attempt_official_verification(normalized, lookup)}
    result["verified_at"] = _now()
    return save_verification_result(result)


def verify_documents(documents: Iterable[Any], online: bool | None = None) -> list[dict[str, Any]]:
    results, seen = [], set()
    for document in documents:
        metadata = getattr(document, "metadata", {}) or {}
        normalized = normalize_gr_metadata(metadata)
        if normalized["document_id"] in seen:
            continue
        seen.add(normalized["document_id"])
        try:
            results.append(verify_gr(metadata, online=online))
        except Exception as exc:
            results.append({**normalized, "status": "VERIFICATION_UNAVAILABLE", "error_reason": str(exc),
                            "message": "Verification failed safely; the answer remains available."})
    return results
