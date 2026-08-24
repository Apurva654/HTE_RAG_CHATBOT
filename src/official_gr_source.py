"""Best-effort lookup of a GR on the official Maharashtra portal.

This connector is intentionally separate from the local RAG pipeline.  It does
not retrieve from ChromaDB, generate embeddings, call the LLM, or solve a
CAPTCHA.  A returned ``official_url`` is always an HTTPS URL found in the
official portal response; the connector never constructs a document URL.
"""

from __future__ import annotations

import html
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Callable
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

from gr_verifier import OFFICIAL_GR_PORTAL

logger = logging.getLogger(__name__)

OFFICIAL_HOST = "gr.maharashtra.gov.in"
HUMAN_VERIFICATION_REQUIRED = "human_verification_required"
OFFICIAL_GR_FOUND = "official_gr_found"
OFFICIAL_GR_NOT_FOUND = "official_gr_not_found"
OFFICIAL_LOOKUP_UNAVAILABLE = "official_lookup_unavailable"


@dataclass(frozen=True)
class HTTPResult:
    status_code: int
    headers: dict[str, str]
    body: str


class _LinkParser(HTMLParser):
    """Collect visible anchor text and hrefs without executing page scripts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        values = dict(attrs)
        self._href = values.get("href")
        self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._href is not None:
            self.links.append((self._href, " ".join(self._text).strip()))
            self._href = None
            self._text = []


def _default_fetcher(url: str, timeout: float) -> HTTPResult:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "GR-SAARTHI official-source connector/1.0",
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8", errors="replace")
        headers = {str(key).lower(): str(value) for key, value in response.headers.items()}
        return HTTPResult(int(response.status), headers, body)


def _normalise(value: Any) -> str:
    value = html.unescape(str(value or "")).casefold()
    value = re.sub(r"[^\w\u0900-\u097f]+", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def _official_url(value: str, base_url: str) -> str | None:
    """Return only an actual HTTPS URL on the official GR host."""
    candidate = urljoin(base_url, html.unescape(str(value or "")).strip())
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme != "https" or host != OFFICIAL_HOST:
        return None
    # Fragments are client-side navigation and are not needed for the source.
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path, parsed.params, parsed.query, ""))


def _looks_like_human_gate(status_code: int, headers: dict[str, str], body: str) -> bool:
    haystack = f"{status_code} {headers} {body[:20000]}".casefold()
    markers = (
        "captcha", "recaptcha", "hcaptcha", "verify you are human",
        "access denied", "bot detection", "cloudflare", "security check",
    )
    return any(marker in haystack for marker in markers)


def _lookup_url(portal_url: str, metadata: dict[str, Any]) -> str:
    """Create a portal search request URL, never a document/source URL."""
    fields = {
        "reference": metadata.get("reference") or metadata.get("gr_number"),
        "date": metadata.get("date") or metadata.get("gr_date"),
        "department": metadata.get("department"),
        "subject": metadata.get("subject") or metadata.get("title"),
    }
    query = [(key, str(value).strip()) for key, value in fields.items() if str(value or "").strip()]
    if not query:
        return portal_url
    parsed = urlparse(portal_url)
    existing = parse_qsl(parsed.query, keep_blank_values=True)
    return urlunparse(parsed._replace(query=urlencode(existing + query)))


def _candidate_score(text: str, metadata: dict[str, Any]) -> tuple[int, dict[str, str]]:
    """Score only text visibly present in the official result link."""
    normalised_text = _normalise(text)
    found: dict[str, str] = {}
    score = 0

    fields = (
        ("reference", metadata.get("reference") or metadata.get("gr_number"), 100),
        ("date", metadata.get("date") or metadata.get("gr_date"), 30),
        ("department", metadata.get("department"), 20),
        ("subject", metadata.get("subject") or metadata.get("title"), 10),
    )
    for key, value, weight in fields:
        value_text = _normalise(value)
        if value_text and value_text in normalised_text:
            found[key] = str(value)
            score += weight

    # A reference is the strongest identity signal. Without one, require at
    # least two independent metadata matches before selecting a result.
    reference = fields[0][1]
    if reference and "reference" not in found:
        return 0, found
    if not reference and len(found) < 2:
        return 0, found
    return score, found


def _result(
    *,
    retrieval_status: str,
    verification_status: str = "not_verified",
    **found: str,
) -> dict[str, str]:
    result = {
        **{key: value for key, value in found.items() if value},
        "retrieval_status": retrieval_status,
        "verification_status": verification_status,
        "source_type": "official_government",
    }
    return result


def lookup_official_gr(
    metadata: dict[str, Any] | None,
    *,
    fetcher: Callable[[str, float], HTTPResult] | None = None,
    portal_url: str = OFFICIAL_GR_PORTAL,
    timeout: float = 15.0,
) -> dict[str, str]:
    """Attempt to locate a retrieved GR on the official Maharashtra portal.

    ``fetcher`` is injectable so tests can model a found page, a no-match page,
    or a CAPTCHA response without contacting the portal. The default path is
    best-effort and fail-safe: local RAG callers can ignore any non-found result.
    """
    metadata = dict(metadata or {})
    logger.info("local RAG source found: document_id=%s reference=%s", metadata.get("document_id") or metadata.get("github_path"), metadata.get("reference") or metadata.get("gr_number"))

    if not any(str(metadata.get(key) or "").strip() for key in ("reference", "gr_number", "date", "department", "subject", "title")):
        logger.info("official GR not found: no searchable metadata")
        return _result(retrieval_status=OFFICIAL_GR_NOT_FOUND)

    official_portal_url = _official_url(portal_url, OFFICIAL_GR_PORTAL)
    if not official_portal_url:
        logger.error("official lookup unavailable: invalid official portal URL")
        return _result(retrieval_status=OFFICIAL_LOOKUP_UNAVAILABLE, verification_status="unavailable")

    fetch = fetcher or _default_fetcher
    request_url = _lookup_url(official_portal_url, metadata)
    try:
        response = fetch(request_url, timeout)
    except (urllib.error.HTTPError, PermissionError) as exc:
        status_code = int(getattr(exc, "code", 0) or 0)
        if status_code in {401, 403, 429}:
            logger.warning("human verification required: official portal access restricted (%s)", status_code)
            return _result(retrieval_status=HUMAN_VERIFICATION_REQUIRED)
        logger.warning("official lookup unavailable: HTTP error (%s)", exc)
        return _result(retrieval_status=OFFICIAL_LOOKUP_UNAVAILABLE, verification_status="unavailable")
    except (TimeoutError, OSError, ValueError) as exc:
        logger.warning("official lookup unavailable: %s", exc)
        return _result(retrieval_status=OFFICIAL_LOOKUP_UNAVAILABLE, verification_status="unavailable")

    if _looks_like_human_gate(response.status_code, response.headers, response.body):
        logger.warning("human verification required: CAPTCHA/access restriction detected")
        return _result(retrieval_status=HUMAN_VERIFICATION_REQUIRED)
    if response.status_code >= 400:
        logger.warning("official lookup unavailable: HTTP status %s", response.status_code)
        return _result(retrieval_status=OFFICIAL_LOOKUP_UNAVAILABLE, verification_status="unavailable")

    parser = _LinkParser()
    parser.feed(response.body)
    best: tuple[int, str, str, dict[str, str]] | None = None
    for href, title in parser.links:
        source_url = _official_url(href, official_portal_url)
        if not source_url or not title:
            continue
        score, found = _candidate_score(title, metadata)
        if score and (best is None or score > best[0]):
            best = (score, source_url, title, found)

    if best is None:
        logger.info("official GR not found: no sufficiently matching official result")
        return _result(retrieval_status=OFFICIAL_GR_NOT_FOUND)

    _, source_url, title, found = best
    logger.info("official GR found: %s", source_url)
    return _result(
        retrieval_status=OFFICIAL_GR_FOUND,
        official_url=source_url,
        title=title,
        **found,
    )


__all__ = [
    "HTTPResult",
    "HUMAN_VERIFICATION_REQUIRED",
    "OFFICIAL_GR_FOUND",
    "OFFICIAL_GR_NOT_FOUND",
    "OFFICIAL_LOOKUP_UNAVAILABLE",
    "lookup_official_gr",
]
