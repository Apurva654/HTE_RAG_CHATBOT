"""Safe, opt-in multilingual embedding experiment.

This module never touches the production English collection. It creates and
evaluates a separate collection only when explicitly invoked by a developer.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any
from langchain_core.documents import Document

from document_extractor import detect_document_language, extract_document_text
from rag_chatbot import (
    EMBEDDING_MODEL_EN,
    EMBEDDING_MODEL_MULTILINGUAL,
    MULTILINGUAL_TEST_COLLECTION,
    build_or_load_vector_store,
    embed_documents,
    retrieve_documents,
)

ENGLISH_CONTROL_COLLECTION = "rag_english_test_control"


def build_english_control_store(persist_dir: str = "chroma_db_english_test_control"):
    return build_or_load_vector_store(
        persist_dir=persist_dir,
        embedding_model=EMBEDDING_MODEL_EN,
        collection_name=ENGLISH_CONTROL_COLLECTION,
    )


def copy_test_corpus_to_control(test_store, control_store) -> int:
    data = test_store.get(include=["documents", "metadatas"])
    documents = [Document(page_content=text, metadata=dict(metadata or {}))
                 for text, metadata in zip(data.get("documents", []), data.get("metadatas", [])) if text]
    if documents:
        control_store.add_documents(documents)
    return len(documents)


def prepare_multilingual_model(local_only: bool = False) -> dict[str, Any]:
    """Load the candidate model explicitly and report its local dimension.

    ``local_only=True`` never contacts the model hub. The default CLI path
    requires an explicit ``--prepare-model`` flag before downloading.
    """
    from langchain_huggingface import HuggingFaceEmbeddings

    kwargs = {"model_kwargs": {"local_files_only": True}} if local_only else {}
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_MULTILINGUAL,
            cache_folder=str(Path(__file__).resolve().parent.parent / ".cache" / "huggingface"),
            **kwargs,
        )
        dimension = len(embeddings.embed_query("model dimension check"))
        return {"model": EMBEDDING_MODEL_MULTILINGUAL, "dimension": dimension, "local_only": local_only, "loaded": True}
    except Exception as exc:
        return {"model": EMBEDDING_MODEL_MULTILINGUAL, "local_only": local_only, "loaded": False,
                "error": f"{type(exc).__name__}: {exc}"}


def build_multilingual_test_store(persist_dir: str = "chroma_db_multilingual_test"):
    """Load the isolated candidate-model collection; no production data is used."""
    return build_or_load_vector_store(
        persist_dir=persist_dir,
        embedding_model=EMBEDDING_MODEL_MULTILINGUAL,
        collection_name=MULTILINGUAL_TEST_COLLECTION,
    )


def index_small_corpus(paths: list[str], persist_dir: str = "chroma_db_multilingual_test") -> dict[str, Any]:
    """Index explicitly supplied files into the separate test collection."""
    store = build_multilingual_test_store(persist_dir)
    indexed = 0
    for raw_path in paths:
        path = Path(raw_path)
        data = path.read_bytes()
        extraction = extract_document_text(path.name, data)
        if not extraction.text:
            continue
        documents = embed_documents(
            extraction.text, path.name, str(path), "", "local-test", "test",
            pages=extraction.pages if path.suffix.lower() == ".pdf" else None,
            extraction_method=extraction.method,
            language=detect_document_language(path.name, extraction.text),
        )
        if documents:
            store.add_documents(documents)
            indexed += 1
    return {"collection": MULTILINGUAL_TEST_COLLECTION, "model": EMBEDDING_MODEL_MULTILINGUAL, "indexed": indexed}


def index_existing_language_samples(production_store, language: str, limit_documents: int = 5,
                                    persist_dir: str = "chroma_db_multilingual_test") -> dict[str, Any]:
    """Re-embed a small set of real indexed GR chunks into the test collection.

    This reads the existing collection and writes only to the separate
    multilingual collection; it never changes production vectors.
    """
    test_store = build_multilingual_test_store(persist_dir)
    data = production_store.get(include=["documents", "metadatas"])
    grouped: dict[str, list[Document]] = {}
    for text, metadata in zip(data.get("documents", []), data.get("metadatas", [])):
        metadata = metadata or {}
        filename = str(metadata.get("filename", ""))
        detected = metadata.get("language") or ("mr" if ".mr." in filename.lower() else "en")
        if detected != language or not text:
            continue
        grouped.setdefault(filename, []).append(Document(page_content=text, metadata=dict(metadata)))
    selected = list(grouped.items())[:limit_documents]
    docs = [doc for _, chunks in selected for doc in chunks]
    if docs:
        test_store.add_documents(docs)
    return {"language": language, "documents": len(selected), "chunks": len(docs), "collection": MULTILINGUAL_TEST_COLLECTION}


def _retrieve_details(store, query: str, top_k: int = 5) -> dict[str, Any]:
    started = time.perf_counter()
    docs = retrieve_documents(store, query, top_k, max(20, top_k), "mmr")
    distances = {}
    scorer = getattr(store, "similarity_search_with_score", None)
    if callable(scorer):
        try:
            for doc, distance in scorer(query, k=max(20, top_k)):
                distances[doc.metadata.get("filename", "unknown")] = round(float(distance), 6)
        except Exception:
            distances = {}
    names = [doc.metadata.get("filename", "unknown") for doc in docs[:top_k]]
    return {
        "top_1": names[:1], "top_3": names[:3], "top_5": names[:5],
        "distances": {name: distances.get(name) for name in names if name in distances},
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "mmr": True,
    }


def _expected_rank(result: dict[str, Any], expected: str | None) -> int | None:
    if not expected:
        return None
    expected = Path(expected).name
    for index, name in enumerate(result.get("top_5", []), start=1):
        if Path(name).name == expected or expected in name:
            return index
    return None


def compare_retrieval(queries: list[str], test_store, production_store, top_k: int = 5,
                      expected_documents: list[str | None] | None = None) -> list[dict[str, Any]]:
    report = []
    for index, query in enumerate(queries):
        expected = (expected_documents or [None] * len(queries))[index]
        row = {"query": query, "expected_document": expected}
        for name, store in (("current_english", production_store), ("multilingual_candidate", test_store)):
            row[name] = _retrieve_details(store, query, top_k)
            row[name]["expected_rank"] = _expected_rank(row[name], expected)
        report.append(row)
    return report


def retrieval_metrics(report: list[dict[str, Any]], model_key: str) -> dict[str, Any]:
    evaluated = [row for row in report if row.get("expected_document")]
    ranks = [row[model_key].get("expected_rank") for row in evaluated]
    ranks = [rank for rank in ranks if rank is not None]
    total = len(evaluated)
    return {
        "evaluated_questions": total,
        "hit_at_1": round(sum(rank <= 1 for rank in ranks) / total, 3) if total else None,
        "hit_at_3": round(sum(rank <= 3 for rank in ranks) / total, 3) if total else None,
        "hit_at_5": round(sum(rank <= 5 for rank in ranks) / total, 3) if total else None,
        "mrr": round(sum(1 / rank for rank in ranks) / total, 3) if total else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare current and multilingual retrieval in separate collections.")
    parser.add_argument("--docs", nargs="*", default=[], help="Small explicitly selected English/Marathi test corpus.")
    parser.add_argument("--queries", nargs="+", default=[], help="Queries to compare when --eval-file is not supplied.")
    parser.add_argument("--report", default="multilingual_retrieval_report.json")
    parser.add_argument("--prepare-model", action="store_true", help="Explicitly download/cache the candidate model once.")
    parser.add_argument("--offline-model-check", action="store_true", help="Load the candidate model without network access.")
    parser.add_argument("--eval-file", help="JSON list of {question, expected_document} cases.")
    args = parser.parse_args()
    if args.prepare_model or args.offline_model_check:
        print(json.dumps(prepare_multilingual_model(local_only=args.offline_model_check), ensure_ascii=False))
        return
    if not args.eval_file and not args.queries:
        parser.error("provide --queries or --eval-file")
    test_store = build_multilingual_test_store()
    if args.docs:
        index_small_corpus(args.docs)
    # Read-only access to the existing production collection is used only to
    # source real Marathi chunks for the isolated test collection.
    production_store = build_or_load_vector_store(
        embedding_model=EMBEDDING_MODEL_EN,
        collection_name="rag_hf_embeddings_google_llm",
    )
    index_existing_language_samples(production_store, "mr", limit_documents=5)
    control_store = build_english_control_store()
    if control_store._collection.count() == 0:
        copy_test_corpus_to_control(test_store, control_store)
    cases = json.loads(Path(args.eval_file).read_text(encoding="utf-8")) if args.eval_file else []
    queries = [case["question"] for case in cases] if cases else args.queries
    expected = [case.get("expected_document") for case in cases] if cases else None
    report = compare_retrieval(queries, test_store, control_store, expected_documents=expected)
    report_payload = {
        "model_a": EMBEDDING_MODEL_EN,
        "model_b": EMBEDDING_MODEL_MULTILINGUAL,
        "collection_a": ENGLISH_CONTROL_COLLECTION,
        "collection_b": MULTILINGUAL_TEST_COLLECTION,
        "results": report,
        "metrics": {
            "current_english": retrieval_metrics(report, "current_english"),
            "multilingual_candidate": retrieval_metrics(report, "multilingual_candidate"),
        },
    }
    Path(args.report).write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": args.report, "rows": len(report), "metrics": report_payload["metrics"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
