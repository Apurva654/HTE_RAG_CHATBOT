"""One-time, idempotent ingestion for the manually supplied GR Saarthi TXT file."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

from dotenv import load_dotenv

from rag_chatbot import (
    EMBEDDING_MODEL_EN,
    build_or_load_vector_store,
    embed_documents,
    extract_document_text,
    retrieve_documents,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FILENAMES = (
    "gr_saarthi_government_dataset.txt",
    "GR_Saarthi_Government_Data.txt",
)


def active_english_store_config() -> tuple[str, str, str]:
    """Mirror the English store selection in web_dashboard.py."""
    multi_enabled = os.getenv("MULTI_DEPARTMENT_RAG_ENABLED", "false").lower() in {
        "1", "true", "yes"
    }
    if multi_enabled:
        return (
            os.getenv("MULTI_DEPARTMENT_EN_PERSIST_DIR", "chroma_db_all_departments_v1"),
            os.getenv("MULTI_DEPARTMENT_EN_COLLECTION", "rag_all_departments_v1"),
            EMBEDDING_MODEL_EN,
        )
    return "chroma_db_hf_google", "rag_hf_embeddings_google_llm", EMBEDDING_MODEL_EN


def ingest_manual_file(path: Path, persist_dir: str, collection_name: str, embedding_model: str) -> dict[str, object]:
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    filename = path.name
    extraction = extract_document_text(filename, data, ocr_enabled=False, language="en")
    if not extraction.text:
        raise ValueError(extraction.warning or f"No text extracted from {path}")

    store = build_or_load_vector_store(persist_dir, embedding_model, collection_name)
    existing = store.get(
        where={
            "$and": [
                {"source": "manual_sample_file"},
                {"filename": filename},
            ]
        }
    )
    existing_ids = existing.get("ids", [])
    existing_metadata = existing.get("metadatas", [])
    if existing_metadata and all(item.get("sha") == sha for item in existing_metadata):
        return {
            "status": "skipped",
            "chunks": len(existing_ids),
            "persist_dir": persist_dir,
            "collection": collection_name,
            "sha": sha,
        }
    if existing_ids:
        store.delete(ids=existing_ids)

    chunks = embed_documents(
        text=extraction.text,
        filename=filename,
        github_path="",
        github_url="",
        sha=sha,
        department="Higher & Technical Education Department",
        extraction_method=extraction.method,
        language="en",
        source="manual_sample_file",
    )
    ids = [f"manual_sample_file:{sha}:{index}" for index in range(len(chunks))]
    if chunks:
        store.add_documents(chunks, ids=ids)

    return {
        "status": "indexed",
        "chunks": len(chunks),
        "persist_dir": persist_dir,
        "collection": collection_name,
        "sha": sha,
    }


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, help="TXT path; defaults to the supplied sample file")
    parser.add_argument("--persist-dir")
    parser.add_argument("--collection-name")
    parser.add_argument("--embedding-model")
    args = parser.parse_args()

    path = args.file
    if path is None:
        path = next((PROJECT_ROOT / "sample_files" / name for name in DEFAULT_FILENAMES if (PROJECT_ROOT / "sample_files" / name).exists()), None)
    if path is None or not path.exists():
        raise FileNotFoundError("Could not find the GR Saarthi sample TXT in sample_files/")
    persist_dir, collection_name, embedding_model = active_english_store_config()
    result = ingest_manual_file(
        path,
        args.persist_dir or persist_dir,
        args.collection_name or collection_name,
        args.embedding_model or embedding_model,
    )
    print(result)

    # Verify both the unfiltered path used by All Departments and the HTE alias path.
    store = build_or_load_vector_store(result["persist_dir"], embedding_model, result["collection"])
    question = "Number of accredited Institutes in HTE department?"
    for label, department in (("all", "All Departments"), ("hte", "Higher and Technical Education Department")):
        docs = retrieve_documents(store, question, 5, 20, "mmr", department=department)
        matches = [doc for doc in docs if doc.metadata.get("filename") == path.name]
        print(label, {"retrieved": len(docs), "sample_file_matches": len(matches), "contains_answer": any("2,375 NAAC-accredited institutions." in doc.page_content for doc in matches)})


if __name__ == "__main__":
    main()
