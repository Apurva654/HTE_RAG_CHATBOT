import json
import os
import ssl
import urllib.request
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

from rag_chatbot import (
    DEFAULT_HF_MODEL,
    DEFAULT_OLLAMA_MODEL,
    answer_question_with_sources,
    build_llm,
    build_or_load_vector_store,
    format_rag_response,
    resolve_model,
    sync_repository,
    list_github_files,
)


st.set_page_config(page_title="DOCVERSE RAG Dashboard", layout="wide")


@st.cache_resource(show_spinner=False)
def get_vector_store(persist_dir, embedding_model):
    return build_or_load_vector_store(
        persist_dir=persist_dir,
        embedding_model=embedding_model,
    )


@st.cache_resource(show_spinner=False)
def get_llm(provider, model):
    return build_llm(provider, model)


def main():
    load_dotenv()

    st.title("DOCVERSE RAG Dashboard")
    st.caption("Ask polished, source-grounded questions directly across Orgpedia GR documents synced from GitHub.")

    with st.sidebar:
        st.header("Settings")
        persist_dir = st.text_input("Vector DB folder", value="chroma_db_hf_google")
        embedding_model = st.text_input(
            "Embedding model",
            value=os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        )

        default_provider = os.getenv("LLM_PROVIDER", "google")
        provider_options = ["google", "ollama", "huggingface", "extractive"]
        try:
            default_index = provider_options.index(default_provider)
        except ValueError:
            default_index = 0
        provider = st.selectbox("LLM provider", provider_options, index=default_index)
        
        if provider == "ollama":
            default_model = DEFAULT_OLLAMA_MODEL
        elif provider == "huggingface":
            default_model = DEFAULT_HF_MODEL
        else:
            default_model = ""
        model = st.text_input("LLM model", value=os.getenv("MODEL", default_model))

        st.write("---")
        st.subheader("Document Sync")
        dept_folder = st.text_input(
            "GitHub Department Folder",
            value="Higher_and_Technical_Education_Department"
        )
        
        if st.button("Sync with GitHub", type="primary"):
            # Clear lru_cache of list_github_files to make sure we query fresh GitHub contents
            list_github_files.cache_clear()
            
            vector_store = get_vector_store(persist_dir, embedding_model)
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def progress_callback(idx, total, name):
                percent = int(((idx + 1) / total) * 100)
                progress_bar.progress(min(percent, 100))
                status_text.text(f"Syncing [{idx + 1}/{total}]: {name}")
                
            with st.spinner("Syncing files from GitHub..."):
                sync_res = sync_repository(
                    department=dept_folder,
                    vector_store=vector_store,
                    progress_callback=progress_callback
                )
                
            progress_bar.empty()
            status_text.empty()
            
            if sync_res.get("success"):
                st.success(
                    f"Sync Completed!\n\n"
                    f"• **New files indexed**: {sync_res['new_indexed']}\n"
                    f"• **Updated files**: {sync_res['updated']}\n"
                    f"• **Skipped files**: {sync_res['skipped']}\n"
                    f"• **Processing time**: {sync_res['elapsed_time']:.2f} seconds"
                )
            else:
                st.error(f"Sync Failed: {sync_res.get('error')}")

    question = st.text_area(
        "Question",
        placeholder="Example: What are all the steps involved in approving a new college?",
        height=120,
    )

    ask = st.button("Ask", type="primary", disabled=not question.strip())

    if ask:
        resolved_model = resolve_model(provider, model.strip() or None)

        if provider == "google" and not os.getenv("GOOGLE_API_KEY"):
            st.error("GOOGLE_API_KEY is missing. Add it to .env or switch LLM provider.")
            return

        if provider == "huggingface" and not (os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")):
            st.error("HUGGINGFACEHUB_API_TOKEN or HF_TOKEN is missing. Add it to .env or switch LLM provider.")
            return

        with st.spinner("Loading vector store..."):
            vector_store = get_vector_store(
                persist_dir,
                embedding_model,
            )

        with st.spinner(f"Generating answer with {provider}..."):
            llm = get_llm(provider, resolved_model)
            result = answer_question_with_sources(
                vector_store=vector_store,
                llm=llm,
                question=question,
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
