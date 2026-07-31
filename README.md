#    ""DOCVERSE""- 🤖🤖🤖 RAG-Powered File Chatbot 

## Local Document Question Answering System

This project is a simple terminal chatbot that answers questions about files on your computer. It reads '.txt' and '.pdf' files from a folder, splits them into chunks, stores searchable embeddings in ChromaDB, retrieves the most relevant chunks for each question, and asks an LLM to answer only from those chunks.

## What The Project Does-📖🔖

1. Loads local '.txt' and '.pdf' files with LangChain document loaders.
2. Splits documents with 'RecursiveCharacterTextSplitter'.
3. Creates embeddings with Hugging Face sentence-transformer embeddings.
4. Stores vectors locally in ChromaDB so indexing is reused between runs.
5. Retrieves the top matching chunks for a user question.
6. Sends those chunks to Gemini through a grounded prompt.
7. Runs an interactive terminal chat loop and shows source files for each answer.

##  Proposed System Architecture:-

The system has seven stages:
1. File loading
2. Chunking
3. Embedding
4. Vector storage
5. Retrieval
6. Prompting
7. Answer generation

## Setup

### Create and activate a virtual environment:

 python -m venv venv

venv\Scripts\activate 

### Install dependencies:

pip install -r requirements.txt


## Run With Google API Key And Hugging Face Embeddings

Create a `.env` file, then add your Google API key:

GOOGLE_API_KEY=your_google_api_key_here

## Run:
 
python src/rag_chatbot.py --docs sample_files --model gemini-2.0-flash --rebuild

## Run With Ollama Local LLM

Install Ollama from https://ollama.com/download, then pull a local chat model:

ollama pull llama3.2

Run the chatbot with Ollama:

python src/rag_chatbot.py --docs sample_files --llm-provider ollama --model llama3.2 --rebuild

For a smaller/faster model, try:

ollama pull qwen2.5:1.5b

python src/rag_chatbot.py --docs sample_files --llm-provider ollama --model qwen2.5:1.5b

If Gemini disconnects, retry with a smaller prompt:

python src/rag_chatbot.py --docs sample_files --model gemini-2.0-flash --top-k 2 --max-context-chars 4000 --max-retries 3

If Gemini quota is exhausted, fix the Google API project by enabling billing or using a Google API key from a project with available Gemini quota.

Only use this no-LLM fallback when Gemini is unavailable and you still want retrieved source passages:

python src/rag_chatbot.py --docs sample_files --llm-provider extractive


## If u have to Use Your Own Folder

Place '.txt' and '.pdf' files in any local folder, then run:

python src/rag_chatbot.py --docs "C:\path\to\your\folder"

To rebuild the vector database after changing files:

python src/rag_chatbot.py --docs "C:\path\to\your\folder" --rebuild
 
### THANK YOU   o(=•ェ•=)m

venv\Scripts\activate
python src/rag_chatbot.py --llm-provider huggingface
streamlit run src/web_dashboard.py
