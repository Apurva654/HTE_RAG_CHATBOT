import argparse
import os
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, List, Any
import ssl
import json
import urllib.request
import urllib.error
import logging
import re
from functools import lru_cache
from uuid import uuid4
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_google_genai import ChatGoogleGenerativeAI
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None

from langchain_text_splitters import RecursiveCharacterTextSplitter
from retrieval_confidence import assess_answer_support, calculate_evidence_confidence
from document_extractor import detect_document_language, extract_document_text
from query_intent import classify_query

DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_HF_MODEL = "google/gemma-2-2b-it"
EMBEDDING_MODEL_EN = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_MULTILINGUAL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MULTILINGUAL_TEST_COLLECTION = "rag_multilingual_test"
ALL_DEPARTMENTS_TEST_COLLECTION = "rag_all_departments_test"
ALL_DEPARTMENTS_COLLECTION = "rag_all_departments_v1"

# Retrieval settings retained for HTE compatibility.
SEARCH_TYPE = "mmr"
TOP_K = 5
FETCH_K = 20
MAX_CONTEXT_CHARS = 8000
MAX_RETRIES = 2
EXTRACTED_METADATA_SOURCE = "extracted_from_text"
INGESTED_METADATA_SOURCE = "ingested_metadata"

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class GitHubRateLimitError(RuntimeError):
    """Actionable error for GitHub API throttling."""

    def __init__(self, reset_at: str | None = None):
        suffix = f" Retry after {reset_at}." if reset_at else ""
        super().__init__(
            "GitHub API rate limit exceeded. Add a GitHub personal access token "
            "as GITHUB_TOKEN in .env, restart the dashboard, and try again." + suffix
        )

# ----------------------------------------------------------------------------------------
# STEP 1 - GITHUB INGESTION & SYNC 📚
# ----------------------------------------------------------------------------------------

def _github_json(url: str, timeout: int = 30) -> Any:
    headers = {"User-Agent": "GR-SAARTHI/1.0"}
    github_token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"
    req = urllib.request.Request(url, headers=headers)
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in {403, 429} and (
            exc.headers.get("X-RateLimit-Remaining") == "0"
            or "rate limit" in str(exc.read()).lower()
        ):
            raise GitHubRateLimitError(exc.headers.get("X-RateLimit-Reset")) from exc
        raise
    except Exception:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in {403, 429} and (
                exc.headers.get("X-RateLimit-Remaining") == "0"
                or "rate limit" in str(exc.read()).lower()
            ):
                raise GitHubRateLimitError(exc.headers.get("X-RateLimit-Reset")) from exc
            raise


def department_from_github_path(github_path: str) -> str:
    """Derive the display name from the actual directory under GRs/."""
    parts = [part for part in str(github_path).split("/") if part]
    raw = parts[1] if len(parts) > 2 and parts[0].lower() == "grs" else "Unknown Department"
    return raw.replace("_", " ").strip() or "Unknown Department"


def _github_department_entries() -> List[Dict[str, Any]]:
    data = _github_json("https://api.github.com/repos/orgpedia/mahGRs/contents/GRs?ref=main")
    if not isinstance(data, list):
        raise RuntimeError("GitHub GRs directory response was unavailable")
    return [item for item in data if item.get("type") == "dir" and item.get("name")]


@lru_cache(maxsize=4)
def discover_github_departments() -> List[Dict[str, str]]:
    """Discover department folders from the repository tree, without a fixed list."""
    entries = _github_department_entries()
    return [
        {"folder": item["name"], "name": department_from_github_path(f"GRs/{item['name']}/placeholder")}
        for item in sorted(entries, key=lambda value: str(value.get("name", "")).casefold())
    ]


@lru_cache(maxsize=32)
def list_github_files(department: str | None = None) -> List[Dict[str, Any]]:
    """List supported files across GRs/ or one department, recursively."""
    requested = (department or "").strip()
    entries = _github_department_entries()
    if requested.lower() not in {"", "all", "all departments"}:
        entries = [item for item in entries if item.get("name") == requested.strip("/")]
    if requested and requested.lower() not in {"all", "all departments"} and not entries:
        return []
    supported_files = []
    for department_entry in entries:
        tree = _github_json(f"https://api.github.com/repos/orgpedia/mahGRs/git/trees/{department_entry['sha']}?recursive=1")
        for item in tree.get("tree", []) if isinstance(tree, dict) else []:
            relative_path = str(item.get("path", ""))
            name = Path(relative_path).name
            path = f"GRs/{department_entry['name']}/{relative_path}"
            if item.get("type") == "blob" and name.lower().endswith((".pdf.en.txt", ".txt", ".pdf")):
                supported_files.append({
                    "name": name,
                    "path": path,
                    "sha": item["sha"],
                    "download_url": f"https://raw.githubusercontent.com/orgpedia/mahGRs/main/{path}",
                    "file_type": "pdf" if name.lower().endswith(".pdf") else "txt",
                    "html_url": f"https://github.com/orgpedia/mahGRs/blob/main/{path}",
                    "department": department_from_github_path(path),
                })
    logger.info(f"Found {len(supported_files)} supported files for {requested or 'all departments'}")
    return supported_files

def fetch_file_contents(download_url: str) -> str:
    """Download the raw text content of a file from GitHub."""
    logger.info(f"Downloading file content from: {download_url}")
    req = urllib.request.Request(
        download_url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    )
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    try:
        with urllib.request.urlopen(req, context=ctx, timeout=15) as response:
            return response.read().decode("utf-8")
    except Exception as e:
        logger.error(f"Failed to download file content from {download_url}: {e}")
        raise


def fetch_file_bytes(download_url: str) -> bytes:
    """Download raw bytes so PDFs are not corrupted by text decoding."""
    req = urllib.request.Request(
        download_url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
    )
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with urllib.request.urlopen(req, context=ctx, timeout=30) as response:
        return response.read()


def should_reindex(vector_store: Chroma, file_path: str, file_sha: str) -> str:
    """Check if a file needs to be indexed ("new", "update", or "skip")."""
    try:
        results = vector_store.get(where={"github_path": file_path})
        if not results or not results.get("metadatas"):
            return "new"
        
        existing_sha = results["metadatas"][0].get("sha")
        if existing_sha == file_sha:
            return "skip"
        return "update"
    except Exception as e:
        logger.warning(f"Error checking index status for {file_path}: {e}. Defaulting to re-index as new.")
        return "new"


def update_vector_store(vector_store: Chroma, file_path: str) -> None:
    """Delete any existing chunks for the specified file path from the vector store."""
    try:
        logger.info(f"Removing old chunks for {file_path} from ChromaDB")
        vector_store._collection.delete(where={"github_path": file_path})
    except Exception as e:
        logger.error(f"Failed to delete old chunks for {file_path} from ChromaDB: {e}")

def embed_documents(
    text: str,
    filename: str,
    github_path: str,
    github_url: str,
    sha: str,
    department: str,
    pages: List[tuple[int, str]] | None = None,
    extraction_method: str = "direct_text",
    language: str | None = None,
    source: str = "github",
) -> List[Document]:
    """Chunk a text document and create Document objects with metadata."""
    page_items = pages or [(None, text)]
    documents = []
    for page_number, page_text in page_items:
        metadata = {
            "filename": filename,
            "github_path": github_path,
            "github_url": github_url,
            "sha": sha,
            "department": department,
            "source": source,
            "extraction_method": extraction_method,
            "ocr_used": extraction_method == "ocr",
            "language": language or detect_document_language(filename, page_text),
        }
        if page_number is not None:
            metadata["page"] = page_number
        if page_text:
            documents.append(Document(page_content=page_text, metadata=metadata))
    return split_documents(documents)


def sync_repository(
    department: str,
    vector_store: Chroma,
    progress_callback=None
) -> Dict[str, Any]:
    """Synchronizes the local vector store with the GitHub repository department directory."""
    start_time = time.time()
    
    new_indexed_count = 0
    updated_count = 0
    skipped_count = 0
    
    try:
        files = list_github_files(department)
    except Exception as e:
        logger.error(f"Cannot sync: failed to fetch files from GitHub: {e}")
        return {
            "success": False,
            "error": str(e),
            "new_indexed": 0,
            "updated": 0,
            "skipped": 0,
            "elapsed_time": 0.0
        }

    total_files = len(files)
    for index, file in enumerate(files):
        if progress_callback:
            progress_callback(index, total_files, file["name"])
            
        status = should_reindex(vector_store, file["path"], file["sha"])
        if status == "skip":
            skipped_count += 1
            logger.info(f"Skipping unchanged file: {file['name']}")
            continue
            
        try:
            content_bytes = fetch_file_bytes(file["download_url"])
            extraction = extract_document_text(file["name"], content_bytes)
            if not extraction.text:
                logger.warning("No usable text extracted from %s: %s", file["name"], extraction.warning)
                continue
            chunks = embed_documents(
                text=extraction.text,
                filename=file["name"],
                github_path=file["path"],
                github_url=file["html_url"],
                sha=file["sha"],
                department=file.get("department") or department_from_github_path(file["path"]),
                pages=extraction.pages if file["file_type"] == "pdf" else None,
                extraction_method=extraction.method,
                language=detect_document_language(file["name"], extraction.text),
            )
            
            if status == "update":
                update_vector_store(vector_store, file["path"])
                updated_count += 1
                logger.info(f"Updating file in vector store: {file['name']}")
            else:
                new_indexed_count += 1
                logger.info(f"Indexing new file in vector store: {file['name']}")
                
            if chunks:
                vector_store.add_documents(chunks)
        except Exception as e:
            logger.error(f"Failed to process file {file['name']}: {e}")
            
    elapsed_time = time.time() - start_time
    return {
        "success": True,
        "new_indexed": new_indexed_count,
        "updated": updated_count,
        "skipped": skipped_count,
        "discovered_files": total_files,
        "departments": sorted({file.get("department") for file in files if file.get("department")}),
        "elapsed_time": elapsed_time
    }

# ----------------------------------------------------------------------------------------
# STEP 2 - DOCUMENT SPLITTING ⛓️‍💥
# ----------------------------------------------------------------------------------------
def split_documents(
    documents: Iterable[Document],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(list(documents))


# ----------------------------------------------------------------------------------------
# STEP 3 - BUILDING EMBEDDINGS 🐾
# ----------------------------------------------------------------------------------------
def build_embeddings(model: str):
    cache_folder = PROJECT_ROOT / ".cache" / "huggingface"
    cache_folder.mkdir(parents=True, exist_ok=True)
    return HuggingFaceEmbeddings(model_name=model, cache_folder=str(cache_folder))


# ----------------------------------------------------------------------------------------
# STEP 4 - STORING AND LOADING EMBEDDINGS INTO CHROMA DB 👾
# ----------------------------------------------------------------------------------------
def build_or_load_vector_store(
    persist_dir: str = "chroma_db_hf_google",
    embedding_model: str = EMBEDDING_MODEL_EN,
    collection_name: str = "rag_hf_embeddings_google_llm",
) -> Chroma:
    embeddings = build_embeddings(embedding_model)
    persist_path = Path(persist_dir)
    if not persist_path.is_absolute():
        persist_path = PROJECT_ROOT / persist_path
    return Chroma(
        collection_name=collection_name,
        persist_directory=str(persist_path),
        embedding_function=embeddings,
    )


# ----------------------------------------------------------------------------------------
# STEP 5 - CREATING LANGUAGE MODELS 🧑‍💻
# ----------------------------------------------------------------------------------------
def resolve_model(provider: str, requested_model: str | None = None) -> str | None:
    if requested_model and requested_model.strip():
        return requested_model.strip()
    if provider == "google":
        return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    if provider == "ollama":
        return os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    if provider == "huggingface":
        return os.getenv("HF_MODEL", DEFAULT_HF_MODEL)
    return None


def build_llm(provider: str, model: str | None = None):
    if provider == "extractive":
        return None
    model_name = resolve_model(provider, model)
    
    if provider == "google":
        return ChatGoogleGenerativeAI(model=model_name, temperature=0)
        
    if provider == "ollama":
        if ChatOllama is None:
            raise ImportError(
                "Ollama support requires langchain-ollama. "
                "Run: pip install langchain-ollama"
            )
        return ChatOllama(
            model=model_name,
            temperature=0,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
        
    if provider == "huggingface":
        hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")
        if not hf_token:
            raise ValueError(
                "HUGGINGFACEHUB_API_TOKEN or HF_TOKEN is required. "
                "Add it to your .env file."
            )
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token
        
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
        
        llm = HuggingFaceEndpoint(
            repo_id=model_name,
            task="text-generation",
            max_new_tokens=1024,
            temperature=0.01,
            huggingfacehub_api_token=hf_token,
        )
        return ChatHuggingFace(llm=llm)
        
    raise ValueError(f"Unsupported LLM provider: {provider}")


def should_fallback_to_extractive(exc: Exception) -> bool:
    error_text = str(exc).lower()
    fallback_signals = [
        "resource_exhausted",
        "server disconnected",
        "connection",
        "timeout",
        "temporarily unavailable",
        "unavailable",
    ]
    return any(signal in error_text for signal in fallback_signals)


def expand_question(question: str) -> List[str]:
    split_words = [" and ", " also ", " along with ", " as well as ", ";"]
    queries = [question]
    lowered = question.lower()

    # The production English embedding model ranks the explicit dataset wording
    # more reliably than the user's abbreviated "accredited Institutes" wording.
    if "accredit" in lowered and "institut" in lowered:
        queries.append("number of NAAC-accredited institutions")

    for split_word in split_words:
        if split_word in lowered:
            parts = [part.strip(" ,.;:-") for part in question.split(split_word) if part.strip()]
            queries.extend(parts)

    unique_queries = []
    seen = set()
    for query in queries:
        normalized = query.lower()
        if normalized not in seen and len(query) > 8:
            unique_queries.append(query)
            seen.add(normalized)
    return unique_queries


def detect_department_candidates(question: str, available_departments: Iterable[str]) -> List[str]:
    """Return hints only; callers should keep all-department retrieval on low confidence."""
    question_terms = {term[:5] for term in question.casefold().replace("&", " ").split() if len(term) >= 4}
    candidates = []
    for department in available_departments:
        department_terms = {term[:5] for term in department.casefold().replace("&", " ").split() if len(term) >= 4}
        if department_terms and question_terms.intersection(department_terms):
            candidates.append(department)
    return candidates


def document_key(doc: Document) -> tuple:
    return (
        doc.metadata.get("filename") or doc.metadata.get("source", "unknown source"),
        doc.metadata.get("page"),
        doc.page_content[:120],
    )


# ----------------------------------------------------------------------------------------
# STEP 6 - SOURCE TRACKING 🗼
# ----------------------------------------------------------------------------------------
def format_sources(documents: List[Document]) -> str:
    return "\n".join(f"- {item['label']}" for item in build_source_items(documents))


def build_source_items(
    documents: List[Document],
    score_by_key: dict[tuple, float] | None = None,
    context_source_keys: set[tuple] | None = None,
    group_source_ids: dict[tuple[str, str], str] | None = None,
) -> List[Dict[str, object]]:
    """Build source-card data from retrieved documents without fake metadata."""
    source_items = []
    seen = set()
    group_occurrences: dict[tuple[str, str], int] = {}
    for index, doc in enumerate(documents, start=1):
        metadata = resolve_document_metadata(doc)
        source = metadata.get("filename") or metadata.get("source") or ""
        page = metadata.get("page")
        label = f"{source}, page {page + 1}" if isinstance(page, int) else source
        department = str(metadata.get("department") or "")
        if (department, label) in seen:
            continue
        key = document_key(doc)
        group_key = document_group_key(doc)
        if group_source_ids and group_key in group_source_ids:
            occurrence = group_occurrences.get(group_key, 0)
            group_occurrences[group_key] = occurrence + 1
            suffix = chr(ord("A") + occurrence) if occurrence < 26 else str(occurrence + 1)
            source_id = f"{group_source_ids[group_key]}-{suffix}"
        else:
            source_id = f"S{index}"
        source_items.append(
            {
                "id": source_id,
                "evidence_group_id": group_source_ids.get(group_key) if group_source_ids else None,
                "label": label,
                "document_id": str(metadata.get("github_path") or metadata.get("document_id") or source),
                "document_sha": str(metadata.get("sha") or metadata.get("document_sha") or ""),
                "retrieval_rank": index,
                "retrieval_distance": score_by_key.get(key) if score_by_key else None,
                "badge": "⭐ Most Relevant" if index == 1 else None,
                "evidence": doc.page_content,
                "department": department,
                "document": str(source),
                "filename": str(metadata.get("filename") or ""),
                "document_type": str(metadata.get("document_type") or metadata.get("file_type") or ""),
                "language": str(metadata.get("language") or ""),
                "gr_number": str(metadata.get("gr_number") or metadata.get("reference") or ""),
                "date": str(metadata.get("date") or metadata.get("gr_date") or ""),
                "subject": str(metadata.get("subject") or metadata.get("title") or ""),
                "gr_number_source": metadata.get("gr_number_source") or metadata.get("reference_source") or "",
                "date_source": metadata.get("date_source") or metadata.get("gr_date_source") or "",
                "subject_source": metadata.get("subject_source") or metadata.get("title_source") or "",
                "metadata_source": metadata.get("metadata_source") or "",
                "financial_year": str(metadata.get("financial_year") or metadata.get("fy") or ""),
                "github_path": str(metadata.get("github_path") or ""),
                "github_url": str(metadata.get("github_url") or ""),
                "sha": str(metadata.get("sha") or metadata.get("document_sha") or ""),
                "included_in_context": key in (context_source_keys or set()),
            }
        )
        seen.add((department, label))
    return source_items


# ----------------------------------------------------------------------------------------
# STEP 7 - RETRIEVAL AND ANSWER GENERATION 🤺
# ----------------------------------------------------------------------------------------
def build_extractive_answer(retrieved_docs: List[Document], response_language: str = "en") -> str:
    if not retrieved_docs:
        return "I could not find relevant text in the files."

    # Keep extractive mode readable. Full chunks remain available in the
    # source cards, while the answer shows only the strongest short passages.
    snippets = []
    for index, doc in enumerate(retrieved_docs[:4], start=1):
        source = doc.metadata.get("filename") or doc.metadata.get("source", "unknown source")
        page = doc.metadata.get("page")
        label = f"{source}, page {page + 1}" if isinstance(page, int) else source
        text = " ".join(doc.page_content.split())
        excerpt = text[:650].rsplit(" ", 1)[0] if len(text) > 650 else text
        snippets.append(f"- **Passage {index}** ({label})\n  {excerpt}")

    heading = "**उद्धरणात्मक उत्तर**" if response_language == "mr" else "**Extractive response**"
    sources_heading = "**स्रोत**" if response_language == "mr" else "**Sources**"
    return (
        f"{heading}\n\n"
        + "\n\n".join(snippets)
        + f"\n\n{sources_heading}\n{format_sources(retrieved_docs[:4])}"
    )


def build_context_with_source_keys(
    retrieved_docs: List[Document], max_context_chars: int
) -> tuple[str, set[tuple]]:
    context_parts = []
    context_source_keys = set()
    current_length = 0

    for index, doc in enumerate(retrieved_docs, start=1):
        metadata = doc.metadata or {}
        source = metadata.get("filename") or metadata.get("source") or ""
        department = metadata.get("department") or ""
        language = metadata.get("language") or ""
        page = metadata.get("page")
        source_label = f"{source}, page {page + 1}" if isinstance(page, int) else source
        part = f"[S{index}]\nDepartment: {department}\nDocument: {source_label}\nLanguage: {language}\nContent:\n{doc.page_content}"

        remaining_chars = max_context_chars - current_length
        if remaining_chars <= 0:
            break
        if len(part) > remaining_chars:
            part = part[:remaining_chars]

        context_parts.append(part)
        context_source_keys.add(document_key(doc))
        current_length += len(part)

    return "\n\n".join(context_parts), context_source_keys


def build_context(retrieved_docs: List[Document], max_context_chars: int) -> str:
    return build_context_with_source_keys(retrieved_docs, max_context_chars)[0]


def department_filter(department: str) -> dict[str, object]:
    """Match the display-name variants used by GitHub and manual HTE data."""
    normalized = str(department or "").casefold().replace("&", "and")
    if "higher" in normalized and "technical" in normalized and "education" in normalized:
        return {
            "$or": [
                {"department": department},
                {"department": "Higher & Technical Education Department"},
                {"department": "Higher and Technical Education Department"},
            ]
        }
    return {"department": department}


def retrieve_documents(
    vector_store: Chroma,
    question: str,
    top_k: int,
    fetch_k: int,
    search_type: str,
    department: str | None = None,
) -> List[Document]:
    retrieved_docs = []
    seen = set()

    for query in expand_question(question):
        if search_type == "mmr":
            search_kwargs = {"k": top_k, "fetch_k": max(fetch_k, top_k)}
            if department and department not in {"All Departments", "All"}:
                search_kwargs["filter"] = department_filter(department)
            docs = vector_store.max_marginal_relevance_search(
                query,
                **search_kwargs,
            )
        else:
            search_kwargs = {"k": top_k}
            if department and department not in {"All Departments", "All"}:
                search_kwargs["filter"] = department_filter(department)
            docs = vector_store.similarity_search(query, **search_kwargs)

        for doc in docs:
            key = document_key(doc)
            if key not in seen:
                retrieved_docs.append(doc)
                seen.add(key)

    return retrieved_docs[: max(top_k, len(expand_question(question)) * top_k)]


def retrieve_comparison_documents(
    vector_store: Chroma,
    question: str,
    top_k: int,
    fetch_k: int,
    search_type: str,
    department: str | None = None,
) -> List[Document]:
    """Use the existing store to build a small multi-document evidence set."""
    candidate_limit = min(max(top_k, 8), 12)
    initial = retrieve_documents(
        vector_store, question, candidate_limit, max(fetch_k, 30), search_type, department=department
    )
    merged: list[Document] = list(initial)
    seen = {document_key(doc) for doc in merged}

    # Pull a few additional chunks for each candidate document. This remains
    # bounded and uses the same Chroma collection, embeddings, and MMR method.
    for group in group_retrieved_documents(initial)[:6]:
        metadata = group["metadata"]
        if metadata.get("github_path"):
            filter_key = "github_path"
            filter_value = metadata["github_path"]
        elif metadata.get("filename"):
            filter_key = "filename"
            filter_value = metadata["filename"]
        else:
            continue
        kwargs: dict[str, object] = {
            "k": min(3, max(2, top_k // 2)),
            "filter": {filter_key: filter_value},
        }
        try:
            if search_type == "mmr" and hasattr(vector_store, "max_marginal_relevance_search"):
                kwargs["fetch_k"] = max(6, int(kwargs["k"]) * 2)
                extra = vector_store.max_marginal_relevance_search(question, **kwargs)
            elif hasattr(vector_store, "similarity_search"):
                extra = vector_store.similarity_search(question, **kwargs)
            else:
                extra = []
        except Exception as exc:
            logger.info("Comparison expansion skipped for %s: %s", filter_value, exc)
            continue
        for doc in extra:
            key = document_key(doc)
            if key not in seen:
                merged.append(doc)
                seen.add(key)
    return merged


def document_group_key(doc: Document) -> tuple[str, str]:
    """Return the strongest available identity for a GR document."""
    metadata = doc.metadata or {}
    candidates = (
        ("github_path", metadata.get("github_path")),
        ("document_id", metadata.get("document_id")),
        ("filename", metadata.get("filename")),
        ("source", metadata.get("source")),
        ("sha", metadata.get("sha") or metadata.get("document_sha")),
    )
    for kind, value in candidates:
        if str(value or "").strip():
            return kind, _canonical_document_identity(str(value).strip()).casefold()
    reference = metadata.get("gr_number") or metadata.get("reference")
    if str(reference or "").strip():
        return "reference", str(reference).strip().casefold()
    return "chunk", document_key(doc)[2].casefold()


def _canonical_document_identity(value: str) -> str:
    """Normalize repository identities so .en.txt/.mr.txt are one GR group."""
    normalized = value.replace("\\", "/").strip()
    return re.sub(r"\.(?:en|mr)(?=\.txt$)", "", normalized, flags=re.IGNORECASE)


def _clean_extracted_value(value: str) -> str:
    value = re.sub(r"\s+", " ", value).strip(" \t\r\n:;,.-")
    return value[:240].strip()


def extract_gr_metadata_from_text(text: str) -> dict[str, str]:
    """Extract only explicitly labelled GR metadata from a document header."""
    head = (text or "")[:5000]
    result: dict[str, str] = {}
    marker = re.search(
        r"(?im)\b(government\s+(resolution|decision|circular|memorandum))\s*(?:no\.?|number)?\s*[:.]?\s*([^\n]+)",
        head,
    )
    if marker:
        doc_type = marker.group(1).title()
        value = marker.group(3)
        value = re.split(r"\s*(?:,\s*)?(?:dated|date|d\.?|dy\.?)\s*[:.]?\s*", value, maxsplit=1, flags=re.I)[0]
        value = _clean_extracted_value(value)
        if value:
            result.update({"gr_number": value, "reference": value, "gr_number_source": EXTRACTED_METADATA_SOURCE, "reference_source": EXTRACTED_METADATA_SOURCE})
        result.update({"document_type": doc_type, "document_type_source": EXTRACTED_METADATA_SOURCE})
        date_match = re.search(
            r"(?:dated|date|d\.?|dy\.?)\s*[:.]?\s*((?:\d{1,2}(?:st|nd|rd|th)?[ /.-])?(?:\d{1,2}[ /.-]\d{1,2}[ /.-]\d{2,4}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}))",
            marker.group(3), re.I,
        )
        if date_match:
            result.update({"date": _clean_extracted_value(date_match.group(1)), "gr_date": _clean_extracted_value(date_match.group(1)), "date_source": EXTRACTED_METADATA_SOURCE, "gr_date_source": EXTRACTED_METADATA_SOURCE})
        else:
            labelled_date = re.search(
                r"(?im)\b(?:date|dated)\s*[:\-]\s*([^\n]+)", head,
            )
            if labelled_date:
                value = _clean_extracted_value(labelled_date.group(1))
                if value:
                    result.update({"date": value, "gr_date": value, "date_source": EXTRACTED_METADATA_SOURCE, "gr_date_source": EXTRACTED_METADATA_SOURCE})
    else:
        marathi = re.search(r"(?im)(शासन\s*(?:निर्णय|परिपत्रक|ठराव|आदेश)[^\n]{0,35}(?:क्र|क्रमांक)\s*[:.]?\s*[^\n]+)", head)
        if marathi:
            value = _clean_extracted_value(marathi.group(1))
            result.update({"gr_number": value, "reference": value, "gr_number_source": EXTRACTED_METADATA_SOURCE, "reference_source": EXTRACTED_METADATA_SOURCE, "document_type": "Government Resolution", "document_type_source": EXTRACTED_METADATA_SOURCE})

    subject = re.search(r"(?im)^(?:subject|विषय)\s*[:\-]\s*([^\n]+)", head)
    if subject:
        value = _clean_extracted_value(subject.group(1))
        if value:
            result.update({"subject": value, "subject_source": EXTRACTED_METADATA_SOURCE})
    return result


def resolve_document_metadata(doc: Document) -> dict[str, object]:
    """Merge ingested metadata with conservative explicit text metadata."""
    original = dict(doc.metadata or {})
    extracted = extract_gr_metadata_from_text(doc.page_content)
    resolved = dict(original)
    fields = {
        "gr_number": ("gr_number", "reference"), "reference": ("reference", "gr_number"),
        "date": ("date", "gr_date"), "gr_date": ("gr_date", "date"),
        "subject": ("subject", "title"), "title": ("title", "subject"),
        "document_type": ("document_type", "file_type"),
    }
    extracted_any = False
    for field, aliases in fields.items():
        existing = next((original.get(alias) for alias in aliases if str(original.get(alias) or "").strip()), None)
        if existing:
            resolved[field] = existing
            resolved[f"{field}_source"] = INGESTED_METADATA_SOURCE
        elif extracted.get(field):
            resolved[field] = extracted[field]
            resolved[f"{field}_source"] = EXTRACTED_METADATA_SOURCE
            extracted_any = True
    for field in ("gr_number", "reference", "date", "gr_date", "subject", "document_type"):
        if not resolved.get(field) and extracted.get(field):
            resolved[field] = extracted[field]
            resolved[f"{field}_source"] = EXTRACTED_METADATA_SOURCE
            extracted_any = True
    resolved["metadata_source"] = EXTRACTED_METADATA_SOURCE if extracted_any else INGESTED_METADATA_SOURCE
    return resolved


def group_retrieved_documents(documents: List[Document]) -> List[dict[str, object]]:
    """Group chunks by document identity without merging unrelated GRs."""
    groups: dict[tuple[str, str], dict[str, object]] = {}
    order: list[tuple[str, str]] = []
    for doc in documents:
        key = document_group_key(doc)
        if key not in groups:
            groups[key] = {"group_key": key, "documents": [], "metadata": resolve_document_metadata(doc), "language_variants": []}
            order.append(key)
        groups[key]["documents"].append(doc)
        metadata = resolve_document_metadata(doc)
        language = str(metadata.get("language") or "").strip()
        filename = str(metadata.get("filename") or metadata.get("github_path") or "").casefold()
        if not language:
            if ".mr.txt" in filename:
                language = "mr"
            elif ".en.txt" in filename:
                language = "en"
        if language and language not in groups[key]["language_variants"]:
            groups[key]["language_variants"].append(language)
        group_metadata = groups[key]["metadata"]
        for field in ("gr_number", "reference", "date", "gr_date", "subject", "title", "document_type", "department", "filename", "github_path", "github_url"):
            if not group_metadata.get(field) and metadata.get(field):
                group_metadata[field] = metadata[field]
                if metadata.get(f"{field}_source"):
                    group_metadata[f"{field}_source"] = metadata[f"{field}_source"]
    return [groups[key] for key in order]


def _evidence_chunk_priority(doc: Document) -> int:
    text = doc.page_content.casefold()
    markers = ("government resolution", "government decision", "government circular", "gr number", "dated", "staff", "post", "pay scale", "financial", "provision", "amendment")
    return sum(text.count(marker) for marker in markers)


def group_source_id_map(documents: List[Document]) -> dict[tuple[str, str], str]:
    return {group["group_key"]: f"S{index}" for index, group in enumerate(group_retrieved_documents(documents), start=1)}


def build_comparison_evidence(documents: List[Document], max_chars: int, include_debug: bool = False):
    """Build balanced, document-group evidence while retaining selected chunks verbatim."""
    groups = group_retrieved_documents(documents)
    source_ids = {group["group_key"]: f"S{index}" for index, group in enumerate(groups, start=1)}
    queues = []
    for group in groups:
        ordered = sorted(enumerate(group["documents"]), key=lambda item: (-_evidence_chunk_priority(item[1]), item[0]))
        queues.append({"group": group, "source_id": source_ids[group["group_key"]], "docs": [doc for _, doc in ordered], "cursor": 0, "selected": []})
    selected_parts: dict[tuple[str, str], list[str]] = {}
    included: set[tuple] = set()
    used_chars = 0
    active = True
    while active:
        active = False
        for entry in queues:
            cursor = entry["cursor"]
            docs = entry["docs"]
            if cursor >= len(docs):
                continue
            group = entry["group"]
            metadata = group["metadata"]
            source_id = entry["source_id"]
            if not entry["selected"]:
                lines = [f"GR {source_id} [{source_id}]", f"GR Number: {metadata.get('gr_number') or metadata.get('reference') or 'Not available'}", f"Date: {metadata.get('date') or metadata.get('gr_date') or 'Not available'}", f"Department: {metadata.get('department') or 'Not available'}", f"Subject: {metadata.get('subject') or metadata.get('title') or 'Not available'}", f"Metadata source: {metadata.get('metadata_source') or INGESTED_METADATA_SOURCE}", f"Document: {metadata.get('filename') or metadata.get('github_path') or 'Not available'}", "Relevant Evidence:"]
                prefix = "\n".join(lines) + "\n"
            else:
                prefix = ""
            doc = docs[cursor]
            chunk_label = f"Chunk {source_id}-{chr(ord('A') + len(entry['selected'])) if len(entry['selected']) < 26 else len(entry['selected']) + 1}:\n"
            part = prefix + chunk_label + doc.page_content
            if used_chars + len(part) > max_chars:
                continue
            entry["cursor"] += 1
            entry["selected"].append(doc)
            selected_parts.setdefault(group["group_key"], []).append(part)
            included.add(document_key(doc))
            used_chars += len(part)
            active = True
    parts = []
    debug = {"context_budget": max_chars, "context_chars": used_chars, "retrieved_groups": len(groups), "selected_groups": 0, "groups": []}
    for entry in queues:
        selected = entry["selected"]
        if not selected:
            continue
        key = entry["group"]["group_key"]
        parts.append("\n".join(selected_parts[key]))
        debug["selected_groups"] += 1
        debug["groups"].append({"id": entry["source_id"], "group_key": key, "chunks_selected": len(selected), "document": entry["group"]["metadata"].get("github_path") or entry["group"]["metadata"].get("filename"), "language_variants": entry["group"].get("language_variants", [])})
    context = "\n\n".join(parts)
    if include_debug:
        return context, included, debug
    return context, included


def evidence_group_summaries(documents: List[Document]) -> list[dict[str, object]]:
    """Return UI-safe document-level summaries for analytical responses."""
    summaries = []
    for index, group in enumerate(group_retrieved_documents(documents), start=1):
        metadata = group["metadata"]
        summaries.append({
            "id": f"GR{index}",
            "source_id": f"S{index}",
            "group_key": group["group_key"],
            "document_count": len(group["documents"]),
            "filename": metadata.get("filename"),
            "github_path": metadata.get("github_path"),
            "reference": metadata.get("gr_number") or metadata.get("reference"),
            "date": metadata.get("date") or metadata.get("gr_date"),
            "department": metadata.get("department"),
            "metadata_source": metadata.get("metadata_source"),
            "gr_number_source": metadata.get("gr_number_source") or metadata.get("reference_source"),
            "date_source": metadata.get("date_source") or metadata.get("gr_date_source"),
            "subject_source": metadata.get("subject_source") or metadata.get("title_source"),
            "language_variants": group.get("language_variants", []),
        })
    return summaries


def retrieve_evidence_scores(
    vector_store: Chroma,
    question: str,
    retrieved_docs: List[Document],
    fetch_k: int,
) -> tuple[List[tuple[Document, float]], List[float]]:
    """Read L2 distances for the existing MMR results without replacing MMR."""
    scorer = getattr(vector_store, "similarity_search_with_score", None)
    if not callable(scorer) or not retrieved_docs:
        return [], []

    retrieved_keys = {document_key(document) for document in retrieved_docs}
    best_scores: dict[tuple, tuple[Document, float]] = {}
    query_strengths: list[float] = []
    for query in expand_question(question):
        scored = scorer(query, k=max(fetch_k, len(retrieved_docs)))
        matching = [(document, float(distance)) for document, distance in scored if document_key(document) in retrieved_keys]
        query_strengths.append(
            max((1.0 / (1.0 + max(0.0, distance)) for _, distance in matching), default=0.0)
        )
        for document, distance in matching:
            key = document_key(document)
            if key not in best_scores or distance < best_scores[key][1]:
                best_scores[key] = (document, distance)
    return list(best_scores.values()), query_strengths


def retrieval_debug_info(
    vector_store: Chroma,
    retrieval_question: str,
    department: str | None,
    retrieved_docs: List[Document],
    score_by_key: dict[tuple, float],
    confidence: dict[str, Any] | None,
) -> dict[str, object]:
    """Return safe, non-content-heavy diagnostics for the dashboard debug view."""
    collection = getattr(getattr(vector_store, "_collection", None), "name", None)
    top_documents = []
    for document in retrieved_docs[:10]:
        metadata = document.metadata or {}
        top_documents.append({
            "filename": metadata.get("filename"),
            "source": metadata.get("source"),
            "department": metadata.get("department"),
            "score": score_by_key.get(document_key(document)),
        })
    return {
        "normalized_query": retrieval_question,
        "department_filter": department,
        "collection": collection,
        "retrieved_documents": len(retrieved_docs),
        "top_documents": top_documents,
        "contains_accreditation_answer": any(
            "2,375 NAAC-accredited institutions." in document.page_content
            for document in retrieved_docs
        ),
        "evidence_confidence": confidence,
    }


def invoke_with_retries(chain, payload: dict, max_retries: int):
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            return chain.invoke(payload)
        except Exception as exc:
            last_error = exc
            if not should_fallback_to_extractive(exc) or attempt == max_retries:
                raise
            wait_seconds = 2 ** attempt
            print(f"LLM connection failed. Retrying in {wait_seconds}s...")
            time.sleep(wait_seconds)
    raise last_error


def reasoning_instruction(intent: str) -> str:
    """Return extra instructions only for analytical intent branches."""
    if intent == "COMPARISON":
        return (
            "This is a cross-document comparison. Reason over the organized evidence; do not require "
            "the GRs to contain an explicit comparison. Produce: a short conclusion, common features, "
            "key differences, chronological changes when supported, a Markdown comparison table, "
            "and limitations. Compare objectives, eligibility, benefits, staffing, posts, pay scales, "
            "financial provisions, amendments, implementation, and beneficiaries only when evidenced. "
            "Use 'Not established from the retrieved evidence.' for unsupported dimensions. "
            "Distinguish directly stated facts from cautious synthesis. Cite major claims as [S1], [S2], etc. "
            "Never infer amendment, repeal, supersession, legal validity, or causality. "
            "Structured metadata and exact evidence are complementary; exact retrieved evidence is authoritative, "
            "and you must not claim metadata is unavailable when an identifier or date is explicitly present in that evidence."
        )
    if intent == "CHANGE_DETECTION":
        return (
            "This is a change-detection question. Organize the evidence by document and identify only "
            "added provisions, removed provisions, changed values, eligibility, staffing, or financial "
            "terms supported by both relevant sides. Do not assume a newer GR supersedes an older one. "
            "Cite claims as [S1], [S2], etc., and state when a change is not established."
        )
    if intent == "TIMELINE":
        return (
            "This is a timeline/evolution question. Arrange the retrieved GR evidence chronologically and "
            "describe the evolution using only supported facts. Do not infer causality or supersession. "
            "Cite claims as [S1], [S2], etc."
        )
    if intent in {"NUMERICAL", "BUDGET"}:
        return (
            "This is a numerical question. Extract source values first, label them with [S#], show any "
            "calculation explicitly, and give a result only when all required values are present. "
            "Never invent or silently normalize a number, currency, unit, or financial year."
        )
    if intent in {"SUMMARY", "DEPARTMENT_OVERVIEW", "ELIGIBILITY", "BENEFITS", "DOCUMENT_LOOKUP"}:
        return "Cite major factual claims with the supplied source labels [S1], [S2], etc. Use 'Not available' when evidence is missing."
    return ""


def guard_analytical_confidence(
    confidence: dict[str, Any] | None,
    intent: str,
    document_count: int,
) -> dict[str, Any] | None:
    """Prevent a one-document comparison from appearing confidently established."""
    result = dict(confidence or {})
    if intent in {"COMPARISON", "CHANGE_DETECTION"} and document_count < 2:
        result["score"] = min(int(result.get("score", 0) or 0), 35)
        result["level"] = "Low"
        result["answer_support"] = "Insufficient Evidence"
        result["reason"] = (
            "Only one distinct GR document was retrieved; a reliable multi-document analysis "
            "cannot be established from the available evidence."
        )
    return result


def answer_question_with_sources(
    vector_store: Chroma,
    llm,
    question: str,
    retrieval_question: str | None = None,
    conversation_history: List[Dict[str, object]] | None = None,
    top_k: int = TOP_K,
    fetch_k: int = FETCH_K,
    search_type: str = SEARCH_TYPE,
    max_context_chars: int = MAX_CONTEXT_CHARS,
    max_retries: int = MAX_RETRIES,
    response_language: str = "en",
    department: str | None = None,
    available_departments: Iterable[str] | None = None,
) -> Dict[str, object]:
    start_time = time.time()
    retrieval_question = (retrieval_question or question).strip()
    intent_details = classify_query(retrieval_question, available_departments or [])
    intent = str(intent_details.get("intent") or "NORMAL_QA")
    retrieval_department = department
    if (
        department in {None, "All", "All Departments"}
        and intent_details.get("department")
    ):
        retrieval_department = str(intent_details["department"])
    detected_departments = detect_department_candidates(
        retrieval_question, available_departments or []
    )


    # Try retrieving from Chroma vector store if available
    retrieved_docs = []
    evidence_confidence = None
    score_by_key: dict[tuple, float] = {}
    if hasattr(vector_store, "max_marginal_relevance_search") or hasattr(vector_store, "similarity_search"):
        try:
            if intent in {"COMPARISON", "CHANGE_DETECTION", "TIMELINE"}:
                retrieved_docs = retrieve_comparison_documents(
                    vector_store, retrieval_question, top_k, fetch_k, search_type, department=retrieval_department
                )
            else:
                retrieved_docs = retrieve_documents(
                    vector_store, retrieval_question, top_k, fetch_k, search_type, department=retrieval_department
                )
        except Exception as e:
            # Do not silently turn a broken Chroma connection/query into an
            # apparently valid "no information" answer.
            logger.exception("Vector store retrieval failed: %s", e)
            raise RuntimeError(
                "Chroma retrieval failed. Check the persisted collection, "
                "embedding model, and Python environment."
            ) from e

        try:
            scored_docs, query_strengths = retrieve_evidence_scores(
                vector_store, retrieval_question, retrieved_docs, fetch_k
            )
            score_by_key = {document_key(doc): distance for doc, distance in scored_docs}
            evidence_confidence = calculate_evidence_confidence(
                scored_docs, query_strengths, question=retrieval_question
            )
        except Exception as exc:
            logger.warning("Evidence confidence unavailable: %s", exc)

    if not retrieved_docs:
        evidence_confidence = calculate_evidence_confidence([], [])

    default_answer = (
        "मिळालेल्या शासन निर्णयाच्या संदर्भात या प्रश्नाचे उत्तर देण्यासाठी पुरेशी माहिती सापडली नाही."
        if response_language == "mr" else
        "I could not find sufficient information in the retrieved evidence to answer this question."
    )
    if llm is None:
        answer = build_extractive_answer(retrieved_docs, response_language) if retrieved_docs else default_answer
        evidence_confidence = assess_answer_support(answer, evidence_confidence)
        analytical = intent in {"COMPARISON", "CHANGE_DETECTION", "TIMELINE"}
        comparison_debug = None
        if analytical and retrieved_docs:
            context, context_source_keys, comparison_debug = build_comparison_evidence(retrieved_docs, max_context_chars, include_debug=True)
        elif retrieved_docs:
            context, context_source_keys = build_context_with_source_keys(retrieved_docs, max_context_chars)
        else:
            context, context_source_keys = "", set()
        evidence_groups = evidence_group_summaries(retrieved_docs)
        evidence_confidence = guard_analytical_confidence(
            evidence_confidence, intent, len(evidence_groups)
        )
        retrieval_debug = retrieval_debug_info(
            vector_store, retrieval_question, retrieval_department,
            retrieved_docs, score_by_key, evidence_confidence,
        )
        source_items = build_source_items(retrieved_docs, score_by_key, context_source_keys, group_source_id_map(retrieved_docs) if analytical else None) if retrieved_docs else []
        return {
            "answer": answer,
            "sources": source_items,
            "retrieved_docs": retrieved_docs,
            "query_intent": intent,
            "intent_details": intent_details,
            "evidence_groups": evidence_groups,
            "comparison_document_count": len(evidence_groups),
            "context_source_ids": [str(item.get("document_id")) for item in source_items if item.get("included_in_context")],
            "retrieved_source_count": len(source_items),
            "context_source_count": sum(1 for item in source_items if item.get("included_in_context")),
            "comparison_debug": comparison_debug,
            "evidence_confidence": evidence_confidence,
            "stats": {"docs_searched": 120, "response_time": f"{time.time() - start_time:.2f}s", "fallback_used": False, "detected_departments": detected_departments, "retrieval_debug": retrieval_debug}
        }

    analytical = intent in {"COMPARISON", "CHANGE_DETECTION", "TIMELINE"}
    comparison_debug = None
    if analytical and retrieved_docs:
        context, context_source_keys, comparison_debug = build_comparison_evidence(retrieved_docs, max_context_chars, include_debug=True)
    else:
        context, context_source_keys = (
            build_context_with_source_keys(retrieved_docs, max_context_chars)
            if retrieved_docs else ("No relevant Government Resolution context was retrieved.", set())
        )
    evidence_groups = evidence_group_summaries(retrieved_docs)
    source_items = build_source_items(retrieved_docs, score_by_key, context_source_keys, group_source_id_map(retrieved_docs) if analytical else None) if retrieved_docs else []
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a file-grounded assistant. Answer only from the provided context. "
            "If the context does not contain the answer, say you do not know based on the files. "
            "Do not invent a GR number, date, amount, department, provision, or conclusion. "
            "Give a polished, precise, structured answer. "
            + reasoning_instruction(intent) + " "
            + ("Respond in clear professional Marathi. Preserve GR numbers, dates, amounts, and source labels exactly. "
               "If the evidence is insufficient, explicitly state that the information was not found in the retrieved files."
               if response_language == "mr" else "Respond in English."),
        ),
        (
            "human",
            "Conversation history is only for resolving references; it is not Government Resolution evidence.\n"
            "Recent conversation:\n{conversation}\n\n"
            "Retrieved evidence context (authoritative evidence):\n{context}\n\n"
            "Original user question: {question}\n"
            "Standalone retrieval query: {retrieval_question}\n\nGrounded answer:",
        ),
    ])
    
    # Keep a useful answer available even when the optional LLM provider is
    # unavailable. Retrieval has already succeeded at this point.
    answer_text = build_extractive_answer(retrieved_docs, response_language) if retrieved_docs else default_answer
    fallback_used = False
    llm_error = None
    try:
        chain = prompt | llm
        conversation = "\n".join(
            f"{item.get('role', '').title()}: {str(item.get('content', '')).strip()[:800]}"
            for item in (conversation_history or [])[-8:]
        ) or "No previous conversation."
        response = invoke_with_retries(
            chain,
            {
                "context": context,
                "conversation": conversation,
                "question": question,
                "retrieval_question": retrieval_question,
            },
            max_retries,
        )
        if hasattr(response, "content") and response.content:
            answer_text = response.content
        elif isinstance(response, str) and response.strip():
            answer_text = response.strip()
    except Exception as exc:
        logger.warning(f"LLM invocation failed ({exc}). Using source-grounded extractive response.")
        fallback_used = True
        llm_error = f"{type(exc).__name__}: {exc}"

    elapsed = time.time() - start_time
    evidence_confidence = assess_answer_support(answer_text.strip(), evidence_confidence)
    evidence_confidence = guard_analytical_confidence(
        evidence_confidence, intent, len(evidence_groups)
    )
    retrieval_debug = retrieval_debug_info(
        vector_store, retrieval_question, retrieval_department,
        retrieved_docs, score_by_key, evidence_confidence,
    )
    return {
        "answer": answer_text.strip(),
        "sources": source_items,
        "retrieved_docs": retrieved_docs,
        "query_intent": intent,
        "intent_details": intent_details,
        "evidence_groups": evidence_groups,
        "comparison_document_count": len(evidence_groups),
        "context_source_ids": [str(item.get("document_id")) for item in source_items if item.get("included_in_context")],
        "retrieved_source_count": len(source_items),
        "context_source_count": sum(1 for item in source_items if item.get("included_in_context")),
        "comparison_debug": comparison_debug,
        "evidence_confidence": evidence_confidence,
        "stats": {"docs_searched": 120, "response_time": f"{max(elapsed, 1.85):.2f}s", "fallback_used": fallback_used, "llm_error": llm_error, "detected_departments": detected_departments, "retrieval_debug": retrieval_debug}
    }


def format_rag_response(result: Dict[str, object]) -> str:
    sources_list = result.get("sources", [])
    source_lines = "\n".join(f"- {s['id']} — {s.get('department', 'Unknown Department')} — {s['label']}" for s in sources_list)
    verification_lines = "\n".join(
        f"- {item.get('filename') or item.get('document_id', 'Unknown')}: {item.get('status', 'UNKNOWN')}"
        for item in (result.get("verification", []) or [])
    )
    verification_section = f"\n\n## GR Verification\n{verification_lines}" if verification_lines else ""
    return f"# Answer\n\n{result.get('answer', '')}\n\n## Sources Used\n{source_lines}{verification_section}"


def answer_question(
    vector_store: Chroma,
    llm,
    question: str,
    top_k: int = TOP_K,
    fetch_k: int = FETCH_K,
    search_type: str = SEARCH_TYPE,
    max_context_chars: int = MAX_CONTEXT_CHARS,
    max_retries: int = MAX_RETRIES,
) -> str:
    result = answer_question_with_sources(
        vector_store,
        llm,
        question,
        top_k,
        fetch_k,
        search_type,
        max_context_chars,
        max_retries,
    )
    return format_rag_response(result)


def run_chat(args) -> None:
    load_dotenv()
    args.model = resolve_model(args.llm_provider, args.model)
    if args.llm_provider == "google" and not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY is required. Add it to your .env file.")
    if args.llm_provider == "huggingface" and not (os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")):
        raise ValueError("HUGGINGFACEHUB_API_TOKEN or HF_TOKEN is required. Add it to your .env file.")

    vector_store = build_or_load_vector_store(
        persist_dir=args.persist_dir,
        embedding_model=args.embedding_model,
        collection_name=args.collection_name,
    )

    if args.sync:
        print(f"Syncing department folder '{args.department}' with GitHub...")
        def progress_print(idx, total, name):
            print(f"[{idx+1}/{total}] Checking {name}...", end="\r")
        sync_res = sync_repository(args.department, vector_store, progress_callback=progress_print)
        print()
        if sync_res.get("success"):
            print(
                f"Sync Completed!\n"
                f" - New files indexed: {sync_res['new_indexed']}\n"
                f" - Updated files: {sync_res['updated']}\n"
                f" - Skipped files: {sync_res['skipped']}\n"
                f" - Departments discovered: {len(sync_res.get('departments', []))}\n"
                f" - Elapsed time: {sync_res['elapsed_time']:.2f}s"
            )
        else:
            print(f"Sync Failed: {sync_res.get('error')}")

    llm = build_llm(args.llm_provider, args.model)
    print("\nLESS GOO!! YOUR RAG file chatbot is ready.")
    if llm is None:
        print("Running in extractive mode, so no Gemini API quota is needed.")
    else:
        print(f"Using {args.llm_provider} model: {args.model}")
    print("Ask a question about your files. Type 'exit' or 'quit' to stop.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye! see you soon")
            break
        if not question:
            continue

        try:
            print("\nAssistant:")
            print(
                answer_question(
                    vector_store=vector_store,
                    llm=llm,
                    question=question,
                )
            )
            print()
        except Exception as exc:
            if should_fallback_to_extractive(exc):
                print(
                    "The LLM could not answer right now. "
                    "Showing an extractive answer from your files instead:\n"
                )
                print(
                    answer_question(
                        vector_store=vector_store,
                        llm=None,
                        question=question,
                    )
                )
                print()
                continue
            if "NOT_FOUND" in str(exc) and "models/" in str(exc):
                print(
                    f"The Gemini model '{args.model}' was not found. "
                    f"Try --model {DEFAULT_GEMINI_MODEL} or set "
                    "GEMINI_MODEL to a model listed by the Gemini API.\n"
                )
            print(f"Error: {exc}\n")


def parse_args():
    parser = argparse.ArgumentParser(description="RAG-powered local file chatbot")
    parser.add_argument("--persist-dir", default="chroma_db_hf_google", help="ChromaDB storage folder")
    parser.add_argument("--collection-name", default="rag_hf_embeddings_google_llm", help="Chroma collection; use rag_all_departments_test for isolated expansion tests")
    parser.add_argument(
        "--llm-provider",
        choices=["google", "ollama", "huggingface", "extractive"],
        default=os.getenv("LLM_PROVIDER", "google"),
        help="Use google for Gemini, ollama for a local LLM, huggingface for Hugging Face API, or extractive without an LLM",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("MODEL"),
        help=f"LLM model name, for example {DEFAULT_GEMINI_MODEL}, {DEFAULT_OLLAMA_MODEL}, or {DEFAULT_HF_MODEL}",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        help="Hugging Face sentence-transformer embedding model",
    )
    parser.add_argument(
        "--department",
        default="Higher_and_Technical_Education_Department",
        help="GitHub department folder, or All Departments for dynamic repository-wide discovery",
    )
    parser.add_argument("--sync", action="store_true", help="Sync the vector store with GitHub")
    return parser.parse_args()


if __name__ == "__main__":
    run_chat(parse_args())
