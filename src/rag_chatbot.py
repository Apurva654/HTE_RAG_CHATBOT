"""
                                    DEPENDENCIES🔎
"""
import argparse   
#Imports Python command-line parser.
# allows changing folders/models/settings without editing code 
# or hardcoding the values again.
import os
#Used to access environment variables.
import shutil
#Provides file operations like deleting folders.
import time
#Used to wait before retrying transient API failures.
from pathlib import Path
#used for Modern path handling.
from typing import Dict, Iterable, List
#used for type hints.
from uuid import uuid4
#Used to create a fresh ChromaDB folder if Windows locks the old one.
from dotenv import load_dotenv
#Loads variables from .env
from langchain_core.documents import Document
#Document object used by LangChain.
from langchain_core.prompts import ChatPromptTemplate
#Creates prompt templates.
from langchain_chroma import Chroma
# Imports Chroma vector database for storing the embeddings
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
#used for loading multiple files from folder, pdf files, text files.
from langchain_google_genai import ChatGoogleGenerativeAI
# Creates Gemini chat models.
from langchain_huggingface import HuggingFaceEmbeddings
# Creates Hugging Face embeddings.
try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Splits large documents into smaller chunks

DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_MAX_CONTEXT_CHARS = 8000
DEFAULT_MAX_RETRIES = 2
DEFAULT_FETCH_K = 20

#----------------------------------------------------------------------------------------
"""                      STEP 1-   DOCUMENT LOADING 📚
    Load all supported files from a folder using LangChain document loaders.
"""
def load_documents(folder: str) -> List[Document]:
    
    folder_path = Path(folder)
    if not folder_path.exists() or not folder_path.is_dir():
        raise ValueError(f"Document folder does not exist: {folder}")

    documents: List[Document] = []

    txt_loader = DirectoryLoader(
        str(folder_path),
        glob="**/*.txt",
        loader_cls=TextLoader,               #Specifies loader type.
        loader_kwargs={"encoding": "utf-8"}, #Encoding for text files.
        show_progress=True,
    )
    pdf_loader = DirectoryLoader(
        str(folder_path),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )

    for loader in (txt_loader, pdf_loader):
        documents.extend(loader.load())       #Loads all files and combines them.

    return documents

#----------------------------------------------------------------------------------------
"""                     STEP 2- DOCUMENT SPLITTING ⛓️‍💥
        Break large text into smaller pieces to optimize computational resources.
"""
def split_documents(
    documents: Iterable[Document],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter( #Prevents loss of context.
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(list(documents))

#----------------------------------------------------------------------------------------
"""                     STEP 3- BUILDING EMBEDDINGS 🐾
      used to convert text into vector databases for semantic search.
"""
def build_embeddings(model: str):
    cache_folder = Path(".cache") / "huggingface"
    cache_folder.mkdir(parents=True, exist_ok=True)
    return HuggingFaceEmbeddings(model_name=model, cache_folder=str(cache_folder))

#----------------------------------------------------------------------------------------
"""                 STEP 4-STORING AND LOADING EMBEDDINGS INTO CHROMA DB 👾
      it is responsible for reusing or rebuilding the Chroma vector database
"""
def build_or_load_vector_store(
    docs_folder: str,
    persist_dir: str,
    rebuild: bool,
    embedding_model: str,
) -> Chroma:
    embeddings = build_embeddings(embedding_model)
    persist_path = Path(persist_dir)
    collection_name = "rag_hf_embeddings_google_llm"
    
    if rebuild and persist_path.exists():
    #If user requested rebuilding AND the database folder already exists
        try:
            shutil.rmtree(persist_path) #Deletes old DB
        except PermissionError:
        #This catches an error if the folder cannot be deleted.
            persist_path = Path(f"{persist_dir}_fresh_{uuid4().hex[:8]}")
        #Instead of failing, it creates a new folder name.
            print(
                f"Could not clear locked ChromaDB folder. "
                f"Using fresh index folder instead: {persist_path}"
            )
        persist_dir = str(persist_path)
        #because Chroma expects a string path.

    if persist_path.exists() and any(persist_path.iterdir()) and not rebuild:
        #If DB folder exists AND folder contains data AND rebuild wasn't requested
        print(f"Using existing ChromaDB index at: {persist_dir}")
         #This loads the already-created database.
        return Chroma(
            collection_name=collection_name,
            persist_directory=persist_dir,
            embedding_function=embeddings,
        )

    print("Loading files...") #Loads files.
    documents = load_documents(docs_folder)
    if not documents:
        raise ValueError(
            f"No .txt or .pdf files found in {docs_folder}. Add files and try again."
        )

    print(f"Loaded {len(documents)} document pages/files.") #Chunks them.
    chunks = split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    print("Building ChromaDB index...") # chunking, embedding, and storing of vectors
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    print(f"Index saved at: {persist_dir}")
    return vector_store
#----------------------------------------------------------------------------------------
"""                   STEP 5- CREATING LANGUAGE MODELS 🧑‍💻
      used to Create the language model instance for generating responses.
"""
def resolve_model(provider: str, requested_model: str | None) -> str | None:
    if requested_model:
        return requested_model
    if provider == "google":
        return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    if provider == "ollama":
        return os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    return None


def build_llm(provider: str, model: str | None):
    if provider == "extractive":
        return None
    if provider == "google":
        return ChatGoogleGenerativeAI(model=model, temperature=0)
    if provider == "ollama":
        if ChatOllama is None:
            raise ImportError(
                "Ollama support requires langchain-ollama. "
                "Run: pip install langchain-ollama"
            )
        return ChatOllama(
            model=model,
            temperature=0,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")
    # Low temperature keeps answers deterministic.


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
        doc.metadata.get("source", "unknown source"),
        doc.metadata.get("page"),
        doc.page_content[:120],
    )

#----------------------------------------------------------------------------------------
"""                   STEP 6- SOURCE TRACKING🗼
      used to extracts document metadata so the chatbot can show exactly 
      which files/pages were used to generate the answer,
      so the RAG system becomes traceable and grounded
"""
def format_sources(documents: List[Document]) -> str:
    return "\n".join(f"- {item['label']}" for item in build_source_items(documents))


def build_source_items(documents: List[Document]) -> List[Dict[str, str]]:
    source_items = []
    seen = set()
    for index, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown source")
        page = doc.metadata.get("page")
        label = f"{source}, page {page + 1}" if isinstance(page, int) else source
        if label in seen:
            continue
        text = " ".join(doc.page_content.split())
        source_items.append(
            {
                "id": f"S{index}",
                "label": label,
                "snippet": text[:700],
            }
        )
        seen.add(label)
    return source_items
#----------------------------------------------------------------------------------------

"""               STEP 7- RETRIEVAL AND ANSWER GENERATION🤺
     This is the core RAG pipeline, it retrieves relevant document chunks,
       builds context, sends it to the LLM, and returns the answer with sources.
"""
def build_extractive_answer(retrieved_docs: List[Document]) -> str:
    if not retrieved_docs:
        return "I could not find relevant text in the files."

    snippets = []
    for index, doc in enumerate(retrieved_docs, start=1):
        text = " ".join(doc.page_content.split())
        snippets.append(f"{index}. {text}")

    return (
        "Gemini was not used. Here are the most relevant passages found in your files:\n\n"
        + "\n\n".join(snippets)
        + f"\n\nSources:\n{format_sources(retrieved_docs)}"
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
            print(f"Gemini connection failed. Retrying in {wait_seconds}s...")
            time.sleep(wait_seconds)
    raise last_error


def answer_question_with_sources(
    vector_store: Chroma,
    llm,
    question: str,
    top_k: int,
    fetch_k: int,
    search_type: str,
    max_context_chars: int,
    max_retries: int,
) -> Dict[str, object]:
    retrieved_docs = retrieve_documents(vector_store, question, top_k, fetch_k, search_type)
    source_items = build_source_items(retrieved_docs)

    if llm is None:
        return {
            "answer": build_extractive_answer(retrieved_docs),
            "sources": source_items,
            "retrieved_docs": retrieved_docs,
        }

    context = build_context(retrieved_docs, max_context_chars)
    prompt = ChatPromptTemplate.from_messages( 
        [ #creates instructions for the LLM
            (
                "system",
                "You are a file-grounded assistant. Answer only from the provided "
                "context. If the context does not contain the answer, say you do "
                "not know based on the files. Give a polished, precise, structured "
                "answer. For questions combining multiple GRs or documents, merge "
                "the requirements carefully, call out differences or missing details, "
                "and cite source IDs like [S1] beside important claims.",
            ),
            (
                "human",
                "Context:\n{context}\n\nQuestion: {question}\n\nGrounded answer:",
            ),
        ]
    )
    chain = prompt | llm   #Pipeline
    response = invoke_with_retries(
        chain,
        {"context": context, "question": question},
        max_retries,
    )
    answer = response.content if hasattr(response, "content") else str(response)

    return {
        "answer": answer.strip(),
        "sources": source_items,
        "retrieved_docs": retrieved_docs,
    }


def format_rag_response(result: Dict[str, object]) -> str:
    source_lines = "\n".join(f"- {source['label']}" for source in result["sources"])
    return f"{result['answer']}\n\nSources:\n{source_lines}"


def answer_question(
    vector_store: Chroma,
    llm,
    question: str,
    top_k: int,
    fetch_k: int,
    search_type: str,
    max_context_chars: int,
    max_retries: int,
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

#----------------------------------------------------------------------------------------
"""                   STEP 8- CREATING THE CHAT ENGINE 🧑‍💻
      used to Create the language model instance for generating responses.
"""

def run_chat(args) -> None:
    load_dotenv() #Loads API keys.
    args.model = resolve_model(args.llm_provider, args.model)
    if args.llm_provider == "google" and not os.getenv("GOOGLE_API_KEY"):  #Stops execution if API key is missing.
        raise ValueError("GOOGLE_API_KEY is required. Add it to your .env file.")

    vector_store = build_or_load_vector_store( 
        #Loads an existing vector DB or creates a new one
        docs_folder=args.docs,
        persist_dir=args.persist_dir,
        rebuild=args.rebuild,
        embedding_model=args.embedding_model,
    )


    llm = build_llm(args.llm_provider, args.model)
    print("\n LESS GOO!!🥳 YOUR RAG file chatbot is ready.")
    if llm is None:
        print("Running in extractive mode, so no Gemini API quota is needed.")
    else:
        print(f"Using {args.llm_provider} model: {args.model}")
    print("Ask a question about your files. Type 'exit' or 'quit' to stop.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye! see you soon🫰")
            break
        if not question:   #Ignores blank input.
            continue

        try:
            print("\nAssistant:")
            print(
                answer_question(
                    vector_store,
                    llm,
                    question,
                    args.top_k,
                    args.fetch_k,
                    args.search_type,
                    args.max_context_chars,
                    args.max_retries,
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
                        vector_store,
                        None,
                        question,
                        args.top_k,
                        args.fetch_k,
                        args.search_type,
                        args.max_context_chars,
                        args.max_retries,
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
#----------------------------------------------------------------------------------------
"""                   STEP 9- ARGUMENT PARSING 🕸️
      used to Read user inputs from the command line and 
      converts them into a configuration object for the chatbot.
"""
def parse_args():
    parser = argparse.ArgumentParser(description="RAG-powered local file chatbot")

    #Defines the folder from which files will be loaded
    parser.add_argument("--docs", default="sample_files", help="Folder containing .txt/.pdf files")

    # Defines where the Chroma vector database is stored.
    parser.add_argument("--persist-dir", default="chroma_db_hf_google", help="ChromaDB storage folder")

    parser.add_argument(
        "--llm-provider",
        choices=["google", "ollama", "extractive"],
        default=os.getenv("LLM_PROVIDER", "google"),
        help="Use google for Gemini, ollama for a local LLM, or extractive without an LLM",
    )

    # Defines which LLM model should be used.
    parser.add_argument(
        "--model",
        default=os.getenv("MODEL"),
        help=f"LLM model name, for example {DEFAULT_GEMINI_MODEL} or {DEFAULT_OLLAMA_MODEL}",
    )
    
    # Defines which embedding model generates vectors.
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        help="Hugging Face sentence-transformer embedding model",
    )
    
    #Defines how many chunks the retriever should return.
    parser.add_argument("--top-k", type=int, default=6, help="Number of chunks to retrieve per query")
    parser.add_argument(
        "--fetch-k",
        type=int,
        default=int(os.getenv("FETCH_K", DEFAULT_FETCH_K)),
        help="Candidate chunks to inspect before MMR selects diverse sources",
    )
    parser.add_argument(
        "--search-type",
        choices=["mmr", "similarity"],
        default=os.getenv("SEARCH_TYPE", "mmr"),
        help="Use mmr for diverse multi-document retrieval or similarity for closest matches",
    )
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=int(os.getenv("MAX_CONTEXT_CHARS", DEFAULT_MAX_CONTEXT_CHARS)),
        help="Maximum retrieved context characters to send to Gemini",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=int(os.getenv("MAX_RETRIES", DEFAULT_MAX_RETRIES)),
        help="Number of retries for transient Gemini connection failures",
    )
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the ChromaDB index")
    return parser.parse_args()

#----------------------------------------------------------------------------------------
"""                  MAIN() FUNCTION   
"""
if __name__ == "__main__":
    run_chat(parse_args())
#                                AND WE ARE FINALLY DONE!!🥳🥳
#----------------------------------------------------------------------------------------------
