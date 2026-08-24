"""Independent connector checks; these tests do not contact the government portal."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from official_gr_source import (  # noqa: E402
    HTTPResult,
    HUMAN_VERIFICATION_REQUIRED,
    OFFICIAL_GR_FOUND,
    OFFICIAL_GR_NOT_FOUND,
    OFFICIAL_LOOKUP_UNAVAILABLE,
    lookup_official_gr,
)


METADATA = {
    "document_id": "GRs/Finance/2024-001.txt",
    "reference": "FIN/2024/001",
    "date": "12/06/2024",
    "department": "Finance Department",
    "subject": "Scholarship budget",
    "github_url": "https://github.com/orgpedia/mahGRs/blob/main/GRs/Finance/2024-001.txt",
}


class OfficialGRSourceTests(unittest.TestCase):
    def test_located_gr_returns_only_found_official_fields(self):
        def found_page(url: str, timeout: float) -> HTTPResult:
            self.assertIn("FIN%2F2024%2F001", url)
            return HTTPResult(
                200,
                {"content-type": "text/html"},
                '<a href="/1145/GR/2024/001">FIN/2024/001 | 12/06/2024 | Finance Department | Scholarship budget</a>',
            )

        result = lookup_official_gr(METADATA, fetcher=found_page)
        self.assertEqual(result["retrieval_status"], OFFICIAL_GR_FOUND)
        self.assertEqual(result["source_type"], "official_government")
        self.assertEqual(result["verification_status"], "not_verified")
        self.assertEqual(result["official_url"], "https://gr.maharashtra.gov.in/1145/GR/2024/001")
        self.assertEqual(result["reference"], METADATA["reference"])
        self.assertNotIn("github_url", result)

    def test_no_matching_gr_returns_not_found_without_url(self):
        result = lookup_official_gr(
            METADATA,
            fetcher=lambda url, timeout: HTTPResult(
                200, {}, '<a href="/1145/GR/other">AGRI/2020/999 | Agriculture</a>'
            ),
        )
        self.assertEqual(result["retrieval_status"], OFFICIAL_GR_NOT_FOUND)
        self.assertNotIn("official_url", result)

    def test_captcha_returns_human_verification_required(self):
        result = lookup_official_gr(
            METADATA,
            fetcher=lambda url, timeout: HTTPResult(
                200, {}, "<html>Please complete CAPTCHA to continue.</html>"
            ),
        )
        self.assertEqual(result["retrieval_status"], HUMAN_VERIFICATION_REQUIRED)
        self.assertNotIn("official_url", result)

    def test_network_failure_is_non_fatal(self):
        def unavailable(url: str, timeout: float) -> HTTPResult:
            raise TimeoutError("test timeout")

        result = lookup_official_gr(METADATA, fetcher=unavailable)
        self.assertEqual(result["retrieval_status"], OFFICIAL_LOOKUP_UNAVAILABLE)
        self.assertEqual(result["verification_status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
