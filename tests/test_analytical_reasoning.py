from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_core.documents import Document

from query_intent import classify_query
from rag_chatbot import (
    answer_question_with_sources,
    build_comparison_evidence,
    document_group_key,
    extract_gr_metadata_from_text,
    group_retrieved_documents,
    resolve_document_metadata,
)


DOCS = [
    Document(
        page_content="2010 staffing provision: 10 posts.",
        metadata={
            "filename": "gr-2010.txt", "github_path": "GRs/HTE/gr-2010.txt",
            "reference": "HTE/2010/1", "date": "2010", "department": "HTE",
        },
    ),
    Document(
        page_content="2010 pay scale: Level A.",
        metadata={
            "filename": "gr-2010.txt", "github_path": "GRs/HTE/gr-2010.txt",
            "reference": "HTE/2010/1", "date": "2010", "department": "HTE",
        },
    ),
    Document(
        page_content="2012 staffing provision: 15 posts.",
        metadata={
            "filename": "gr-2012.txt", "github_path": "GRs/HTE/gr-2012.txt",
            "reference": "HTE/2012/1", "date": "2012", "department": "HTE",
        },
    ),
]


class AnalyticalReasoningTests(unittest.TestCase):
    def test_intent_detection_supports_comparison_and_marathi(self):
        result = classify_query("Compare the HTE GRs related to staffing between 2010 and 2012", ["HTE"])
        self.assertEqual(result["intent"], "COMPARISON")
        self.assertEqual(result["date_range"], "2010-2012")
        marathi = classify_query("2010 आणि 2012 च्या शासन निर्णयांची तुलना करा", ["HTE"])
        self.assertEqual(marathi["intent"], "COMPARISON")

    def test_grouping_keeps_each_gr_separate_and_preserves_exact_chunks(self):
        groups = group_retrieved_documents(DOCS)
        self.assertEqual(len(groups), 2)
        self.assertEqual(document_group_key(DOCS[0]), document_group_key(DOCS[1]))
        context, included = build_comparison_evidence(DOCS, 4000)
        self.assertIn("2010 staffing provision: 10 posts.", context)
        self.assertIn("2012 staffing provision: 15 posts.", context)
        self.assertEqual(len(included), 3)

    def test_comparison_uses_adaptive_existing_store_and_same_evidence(self):
        store = FakeStore()
        result = answer_question_with_sources(
            store,
            llm=None,
            question="Compare the HTE GRs related to staffing between 2010 and 2012.",
            top_k=2,
            fetch_k=5,
            response_language="en",
            available_departments=["HTE"],
        )
        self.assertEqual(result["query_intent"], "COMPARISON")
        self.assertEqual(result["comparison_document_count"], 2)
        self.assertEqual(len(result["evidence_groups"]), 2)
        self.assertTrue(any(call[1].get("filter") for call in store.calls))
        self.assertTrue(all(item["included_in_context"] for item in result["sources"]))

    def test_explicit_text_metadata_is_resolved_with_provenance(self):
        doc = Document(
            page_content=(
                "Government Resolution No.: Misc-2018/C.R.56/18/UNI-1\n"
                "Date: 18th of December 2018\nSubject: Staffing and pay scale provisions."
            ),
            metadata={"filename": "gr.pdf.en.txt", "github_path": "GRs/gr.pdf.en.txt"},
        )
        metadata = resolve_document_metadata(doc)
        self.assertEqual(metadata["gr_number"], "Misc-2018/C.R.56/18/UNI-1")
        self.assertEqual(metadata["date"], "18th of December 2018")
        self.assertEqual(metadata["metadata_source"], "extracted_from_text")
        self.assertEqual(extract_gr_metadata_from_text(doc.page_content)["subject_source"], "extracted_from_text")

    def test_english_and_marathi_variants_share_one_group(self):
        english = Document(page_content="English evidence", metadata={"github_path": "GRs/g.pdf.en.txt"})
        marathi = Document(page_content="Marathi evidence", metadata={"github_path": "GRs/g.pdf.mr.txt"})
        self.assertEqual(document_group_key(english), document_group_key(marathi))
        groups = group_retrieved_documents([english, marathi])
        self.assertEqual(len(groups), 1)
        self.assertEqual(set(groups[0]["language_variants"]), {"en", "mr"})

    def test_comparison_selection_is_balanced_across_groups(self):
        docs = [
            Document(page_content="Government Resolution No.: BIG-1\n" + ("staffing evidence " * 120), metadata={"github_path": "GRs/big.txt"}),
            Document(page_content="Government Resolution No.: SMALL-1\nstaffing evidence", metadata={"github_path": "GRs/small-1.txt"}),
            Document(page_content="Government Resolution No.: SMALL-2\npay scale evidence", metadata={"github_path": "GRs/small-2.txt"}),
        ]
        context, included, debug = build_comparison_evidence(docs, 900, include_debug=True)
        self.assertGreaterEqual(debug["selected_groups"], 2)
        self.assertIn("SMALL-1", context)
        self.assertIn("SMALL-2", context)
        self.assertTrue(included)


class FakeStore:
    def __init__(self):
        self.calls = []

    def max_marginal_relevance_search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        filt = kwargs.get("filter") or {}
        if "github_path" in filt:
            return [doc for doc in DOCS if doc.metadata.get("github_path") == filt["github_path"]]
        return DOCS

if __name__ == "__main__":
    unittest.main()
