import json
import os
import ssl
import urllib.request
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

from rag_chatbot import (
    DEFAULT_FETCH_K,
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_OLLAMA_MODEL,
    answer_question_with_sources,
    build_llm,
    build_or_load_vector_store,
    format_rag_response,
    resolve_model,
)


st.set_page_config(page_title="DOCVERSE RAG Dashboard", layout="wide")


@st.cache_resource(show_spinner=False)
def get_vector_store(docs_folder, persist_dir, rebuild, embedding_model):
    return build_or_load_vector_store(
        docs_folder=docs_folder,
        persist_dir=persist_dir,
        rebuild=rebuild,
        embedding_model=embedding_model,
    )


@st.cache_resource(show_spinner=False)
def get_llm(provider, model):
    return build_llm(provider, model)


def download_orgpedia_grs(repo_subfolder: str, dest_folder: str, limit: int = 5) -> list:
    url = f"https://api.github.com/repos/orgpedia/mahGRs/contents/GRs/{repo_subfolder}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    )
    
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    with urllib.request.urlopen(req, context=ctx, timeout=15) as response:
        data = json.loads(response.read().decode())
    
    txt_files = [f for f in data if f["name"].endswith(".pdf.en.txt") and f["type"] == "file"]
    
    dest_path = Path(dest_folder)
    dest_path.mkdir(parents=True, exist_ok=True)
    
    downloaded_files = []
    for f in txt_files[:limit]:
        file_name = f["name"]
        download_url = f["download_url"]
        local_file_path = dest_path / file_name
        
        file_req = urllib.request.Request(
            download_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        )
        with urllib.request.urlopen(file_req, context=ctx, timeout=15) as file_resp:
            content = file_resp.read().decode("utf-8")
        
        with open(local_file_path, "w", encoding="utf-8") as out_f:
            out_f.write(content)
            
        downloaded_files.append(file_name)
        
    return downloaded_files


def main():
    load_dotenv()

    st.title("DOCVERSE RAG Dashboard")
    st.caption("Ask polished, source-grounded questions across your uploaded GRs and documents.")

    with st.sidebar:
        st.header("Settings")
        docs_folder = st.text_input("Documents folder", value="sample_files")
        persist_dir = st.text_input("Vector DB folder", value="chroma_db_hf_google")
        embedding_model = st.text_input(
            "Embedding model",
            value=os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        )

        default_provider = os.getenv("LLM_PROVIDER", "google")
        provider_options = ["google", "ollama", "extractive"]
        try:
            default_index = provider_options.index(default_provider)
        except ValueError:
            default_index = 0
        provider = st.selectbox("LLM provider", provider_options, index=default_index)
        
        default_model = DEFAULT_OLLAMA_MODEL if provider == "ollama" else ""
        model = st.text_input("LLM model", value=os.getenv("MODEL", default_model))

        search_type = st.selectbox("Retrieval type", ["mmr", "similarity"], index=0)
        top_k = st.slider("Chunks per query", min_value=2, max_value=12, value=6)
        fetch_k = st.slider("MMR candidate chunks", min_value=top_k, max_value=50, value=DEFAULT_FETCH_K)
        max_context_chars = st.slider(
            "Max context characters",
            min_value=2000,
            max_value=20000,
            value=DEFAULT_MAX_CONTEXT_CHARS,
            step=1000,
        )
        max_retries = st.slider("LLM retries", min_value=0, max_value=5, value=DEFAULT_MAX_RETRIES)

        rebuild = st.button("Rebuild document index")
        if rebuild:
            get_vector_store.clear()
            st.success("Index rebuild requested. Ask a question to rebuild now.")

        st.write("---")
        st.subheader("Auto-Import Documents")
        with st.expander("Import from Orgpedia GitHub"):
            dept_folder = st.text_input(
                "GitHub Subfolder",
                value="Higher_and_Technical_Education_Department"
            )
            num_files = st.slider("Files to download", min_value=1, max_value=50, value=5)
            
            if st.button("Fetch and Download"):
                with st.spinner("Downloading files from GitHub..."):
                    try:
                        downloaded = download_orgpedia_grs(dept_folder, docs_folder, num_files)
                        if downloaded:
                            st.success(f"Downloaded {len(downloaded)} files to {docs_folder}!")
                            for file_name in downloaded:
                                st.caption(f"✓ {file_name}")
                            get_vector_store.clear()
                            st.info("Vector database cleared. Please rebuild index or ask a question to re-index.")
                        else:
                            st.warning("No new `.pdf.en.txt` files found.")
                    except Exception as e:
                        st.error(f"Failed to download: {e}")

    question = st.text_area(
        "Question",
        placeholder="Example: What are all the steps involved in approving a new college?",
        height=120,
    )

    ask = st.button("Ask", type="primary", disabled=not question.strip())

    if ask:
        resolved_model = resolve_model(provider, model.strip() or None)

        if provider == "google" and not os.getenv("GOOGLE_API_KEY"):
            st.error("GOOGLE_API_KEY is missing. Add it to .env or switch to Ollama.")
            return

        with st.spinner("Loading vector store..."):
            vector_store = get_vector_store(
                docs_folder,
                persist_dir,
                rebuild,
                embedding_model,
            )

        with st.spinner(f"Generating answer with {provider}..."):
            llm = get_llm(provider, resolved_model)
            result = answer_question_with_sources(
                vector_store=vector_store,
                llm=llm,
                question=question,
                top_k=top_k,
                fetch_k=fetch_k,
                search_type=search_type,
                max_context_chars=max_context_chars,
                max_retries=max_retries,
            )

        answer_col, source_col = st.columns([2, 1], gap="large")

        with answer_col:
            st.subheader("Answer")
            st.markdown(result["answer"])

        with source_col:
            st.subheader("Sources Used")
            if not result["sources"]:
                st.info("No sources were retrieved.")
            for source in result["sources"]:
                with st.expander(f"{source['id']} - {source['label']}"):
                    st.write(source["snippet"])

        with st.expander("Copyable full response"):
            st.code(format_rag_response(result), language="markdown")


if __name__ == "__main__":
    main()
