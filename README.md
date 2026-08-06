# GR-SAARTHI — Government Resolution RAG Chatbot

## Overview

This repository contains a local Retrieval-Augmented Generation (RAG) chatbot for Government Resolution documents. It stores text embeddings in ChromaDB, retrieves relevant passages from synced documents, and generates grounded answers using a Hugging Face LLM.

The primary interface is a Streamlit dashboard at `src/web_dashboard.py`.

## Key Features

- Local ChromaDB vector store for fast RAG retrieval
- Hugging Face sentence-transformer embeddings
- Grounded answer generation with a Hugging Face model
- GitHub department sync for Government Resolution content
- Question history and source citation in the dashboard
- Extractive fallback when the LLM is unavailable
- Private SQLite-backed accounts and conversation history
- Conversation-aware follow-up questions within each chat
- Per-response Evidence Confidence from retrieval strength and source support
- Direct PDF extraction with optional local OCR fallback

## Requirements

- Python 3.11 or newer
- `pip` package manager
- `requirements.txt` dependencies installed

## Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the repository root with your Hugging Face token:

   ```text
   HUGGINGFACEHUB_API_TOKEN=hf_your_token_here
   ```

   Authentication also requires the password hashing dependency included in
   `requirements.txt`:

   ```bash
   pip install argon2-cffi
   ```

4. Optional: add Google API support for Gemini or speech/vision features:

   ```text
   GOOGLE_API_KEY=your_google_api_key_here
   ```

## Running the Streamlit Dashboard

Start the dashboard with:

```bash
streamlit run src/web_dashboard.py
```

The app opens in your browser and shows:

- Ask Question tab
- User History tab
- GitHub sync panel for `Higher_and_Technical_Education_Department`

On first run, the app creates `gr_saarthi.sqlite3` in the project root. It
stores users, Argon2 password hashes, conversations, and messages. Every
conversation operation is scoped to the authenticated user's ID. The existing
ChromaDB directories and RAG pipeline remain separate and unchanged.
Follow-up questions use up to the eight most recent messages from the active
user-owned conversation to resolve references before the normal ChromaDB
retrieval step. The original question remains in the visible chat history.
Evidence Confidence is a heuristic, not answer accuracy or a probability. The
current Chroma collection uses L2 distance, where lower distance means stronger
semantic similarity; the score also considers distinct supporting source
documents and coverage of expanded question parts.

PDFs use direct `pypdf` text extraction first. Scanned pages can fall back to
local Tesseract OCR through `pytesseract` and PyMuPDF. Configure `OCR_LANGUAGES`
(`eng`, `mar`, `hin`, or combinations), `TESSERACT_CMD`, `OCR_TEXT_THRESHOLD`,
and `MAX_UPLOAD_SIZE` through `.env` when needed. Tesseract itself must also be
installed on the host and its language packs must be available.

## GitHub Document Sync

In the dashboard, use the `GitHub Department Folder` input to set the repository sync path and click **Sync with GitHub**.

This downloads `.pdf.en.txt` documents and indexes them into ChromaDB.

## Terminal Usage (Optional)

The repository also includes a terminal entry point via `src/rag_chatbot.py`.

Example run:

```bash
python src/rag_chatbot.py --docs sample_files --llm-provider huggingface --model tiiuae/falcon-7b-instruct --rebuild
```

If you want extractive-only answers without an LLM provider:

```bash
python src/rag_chatbot.py --docs sample_files --llm-provider extractive --rebuild
```


