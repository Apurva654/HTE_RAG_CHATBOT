import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_core.documents import Document

from rag_chatbot import (
    build_context,
    build_source_items,
    department_from_github_path,
    embed_documents,
    retrieve_documents,
    detect_department_candidates,
)


def test_department_is_derived_from_repository_path():
    assert department_from_github_path("GRs/Finance_Department/202607221314592705.pdf.en.txt") == "Finance Department"
    assert department_from_github_path("GRs/Public_Health_Department/order.txt") == "Public Health Department"


def test_chunks_preserve_department_and_language_metadata():
    chunks = embed_documents(
        "Financial assistance information.",
        "order.pdf.en.txt",
        "GRs/Finance_Department/order.pdf.en.txt",
        "https://example.test/order",
        "sha-1",
        "Finance Department",
        language="en",
    )
    assert chunks
    assert chunks[0].metadata["department"] == "Finance Department"
    assert chunks[0].metadata["language"] == "en"


def test_context_and_sources_show_department_and_language():
    doc = Document(
        page_content="Support details.",
        metadata={"filename": "order.pdf", "department": "Finance Department", "language": "en", "github_path": "GRs/Finance_Department/order.pdf"},
    )
    context = build_context([doc], 2000)
    source = build_source_items([doc])[0]
    assert "Department: Finance Department" in context
    assert "Language: en" in context
    assert source["department"] == "Finance Department"


def test_department_filter_is_optional_and_forwarded_to_chroma():
    class FakeStore:
        def __init__(self):
            self.kwargs = None

        def max_marginal_relevance_search(self, query, **kwargs):
            self.kwargs = kwargs
            return []

    store = FakeStore()
    retrieve_documents(store, "financial support", 5, 20, "mmr", department="Finance Department")
    assert store.kwargs["filter"] == {"department": "Finance Department"}


def test_department_detection_is_only_a_hint():
    assert detect_department_candidates(
        "What financial assistance is available?",
        ["Finance Department", "Agriculture Department"],
    ) == ["Finance Department"]
