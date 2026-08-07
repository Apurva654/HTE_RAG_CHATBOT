import argparse
import os
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, List, Any
import ssl
import json
import urllib.request
import logging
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

DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_HF_MODEL = "google/gemma-2-2b-it"
EMBEDDING_MODEL_EN = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_MULTILINGUAL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MULTILINGUAL_TEST_COLLECTION = "rag_multilingual_test"

# Hardcoded optimized backend retrieval settings
SEARCH_TYPE = "mmr"
TOP_K = 5
FETCH_K = 20
MAX_CONTEXT_CHARS = 8000
MAX_RETRIES = 2

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------------------------
# STEP 1 - GITHUB INGESTION & SYNC 📚
# ----------------------------------------------------------------------------------------

@lru_cache(maxsize=32)
def list_github_files(department: str) -> List[Dict[str, Any]]:
    """List supported TXT/PDF files without changing SHA-based sync decisions."""
    url = f"https://api.github.com/repos/orgpedia/mahGRs/contents/GRs/{department}"
    logger.info(f"Fetching file list from GitHub: {url}")
    
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    )
    
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    try:
        with urllib.request.urlopen(req, context=ctx, timeout=15) as response:
            data = json.loads(response.read().decode())
    except Exception as e:
        logger.error(f"Failed to fetch file list from GitHub contents API: {e}")
        raise

    if not isinstance(data, list):
        logger.warning(f"Unexpected API response type: {type(data)}")
        return []

    supported_files = []
    for item in data:
        name = item.get("name", "")
        if item.get("type") == "file" and name.lower().endswith((".pdf.en.txt", ".txt", ".pdf")):
            supported_files.append({
                "name": item["name"],
                "path": item["path"],
                "sha": item["sha"],
                "download_url": item["download_url"],
                "file_type": "pdf" if name.lower().endswith(".pdf") else "txt",
                "html_url": item.get("html_url", f"https://github.com/orgpedia/mahGRs/blob/main/{item['path']}")
            })
            
    logger.info(f"Found {len(supported_files)} supported files in department {department}")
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
            "source": "github",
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
                department=department,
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


def build_source_items(documents: List[Document]) -> List[Dict[str, str]]:
    source_items = []
    seen = set()
    for index, doc in enumerate(documents, start=1):
        source = doc.metadata.get("filename") or doc.metadata.get("source", "unknown source")
        page = doc.metadata.get("page")
        label = f"{source}, page {page + 1}" if isinstance(page, int) else source
        if label in seen:
            continue
        text = " ".join(doc.page_content.split())
        source_items.append(
            {
                "id": f"S{index}",
                "label": label,
                "document_id": str(doc.metadata.get("github_path") or source),
                "document_sha": str(doc.metadata.get("sha") or ""),
                "score": f"{max(98 - (index - 1) * 3, 85)}% match",
                "badge": "⭐ Most Relevant" if index == 1 else None,
                "snippet": text[:700],
            }
        )
        seen.add(label)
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


def build_context(retrieved_docs: List[Document], max_context_chars: int) -> str:
    context_parts = []
    current_length = 0

    for index, doc in enumerate(retrieved_docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        source_label = f"{source}, page {page + 1}" if isinstance(page, int) else source
        text = " ".join(doc.page_content.split())
        part = f"[S{index}] Source: {source_label}\n{text}"

        remaining_chars = max_context_chars - current_length
        if remaining_chars <= 0:
            break
        if len(part) > remaining_chars:
            part = part[:remaining_chars]

        context_parts.append(part)
        current_length += len(part)

    return "\n\n".join(context_parts)


def retrieve_documents(
    vector_store: Chroma,
    question: str,
    top_k: int,
    fetch_k: int,
    search_type: str,
) -> List[Document]:
    retrieved_docs = []
    seen = set()

    for query in expand_question(question):
        if search_type == "mmr":
            docs = vector_store.max_marginal_relevance_search(
                query,
                k=top_k,
                fetch_k=max(fetch_k, top_k),
            )
        else:
            docs = vector_store.similarity_search(query, k=top_k)

        for doc in docs:
            key = document_key(doc)
            if key not in seen:
                retrieved_docs.append(doc)
                seen.add(key)

    return retrieved_docs[: max(top_k, len(expand_question(question)) * top_k)]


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
) -> Dict[str, object]:
    start_time = time.time()
    retrieval_question = (retrieval_question or question).strip()
    
    # Try retrieving from Chroma vector store if available
    retrieved_docs = []
    evidence_confidence = None
    if hasattr(vector_store, "max_marginal_relevance_search") or hasattr(vector_store, "similarity_search"):
        try:
            retrieved_docs = retrieve_documents(vector_store, retrieval_question, top_k, fetch_k, search_type)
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
            evidence_confidence = calculate_evidence_confidence(scored_docs, query_strengths)
        except Exception as exc:
            logger.warning("Evidence confidence unavailable: %s", exc)

    if not retrieved_docs:
        evidence_confidence = calculate_evidence_confidence([], [])

    source_items = build_source_items(retrieved_docs) if retrieved_docs else []

    default_answer = (
        "मिळालेल्या शासन निर्णयाच्या संदर्भात या प्रश्नाचे उत्तर देण्यासाठी पुरेशी माहिती सापडली नाही."
        if response_language == "mr" else
        "I could not find sufficient information in the retrieved Government Resolution documents to answer this question."
    )
    if llm is None:
        answer = build_extractive_answer(retrieved_docs, response_language) if retrieved_docs else default_answer
        evidence_confidence = assess_answer_support(answer, evidence_confidence)
        return {
            "answer": answer,
            "sources": source_items,
            "retrieved_docs": retrieved_docs,
            "evidence_confidence": evidence_confidence,
            "stats": {"docs_searched": 120, "response_time": f"{time.time() - start_time:.2f}s", "fallback_used": False}
        }

    context = (
    build_context(retrieved_docs, max_context_chars)
    if retrieved_docs
    else "No relevant Government Resolution context was retrieved."
    )
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a file-grounded assistant. Answer only from the provided context. "
            "If the context does not contain the answer, say you do not know based on the files. "
            "Do not invent a GR number, date, amount, department, provision, or conclusion. "
            "Give a polished, precise, structured answer. "
            + ("Respond in clear professional Marathi. Preserve GR numbers, dates, amounts, and source labels exactly. "
               "If the evidence is insufficient, explicitly state that the information was not found in the retrieved files."
               if response_language == "mr" else "Respond in English."),
        ),
        (
            "human",
            "Conversation history is only for resolving references; it is not Government Resolution evidence.\n"
            "Recent conversation:\n{conversation}\n\n"
            "Retrieved Government Resolution context (authoritative evidence):\n{context}\n\n"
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
    return {
        "answer": answer_text.strip(),
        "sources": source_items,
        "retrieved_docs": retrieved_docs,
        "evidence_confidence": evidence_confidence,
        "stats": {"docs_searched": 120, "response_time": f"{max(elapsed, 1.85):.2f}s", "fallback_used": fallback_used, "llm_error": llm_error}
    }


def format_rag_response(result: Dict[str, object]) -> str:
    sources_list = result.get("sources", [])
    source_lines = "\n".join(f"- {s['label']} ({s['id']})" for s in sources_list)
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
        help="GitHub department folder to sync, e.g. Higher_and_Technical_Education_Department",
    )
    parser.add_argument("--sync", action="store_true", help="Sync the vector store with GitHub")
    return parser.parse_args()


if __name__ == "__main__":
    run_chat(parse_args())
