# DocQuery — Grounded Document Q&A Assistant (RAG)

A local Retrieval-Augmented Generation (RAG) application built with Streamlit, FAISS, HuggingFace embeddings, and Google Gemini. It indexes PDF and TXT documents with page-level metadata and answers queries strictly from retrieved context with source citations.

## Architecture & Design Choices

- **Page-Aware Parsing (`pypdf`):** Extracts text page-by-page and attaches `source` filename and `page` number metadata to every chunk before indexing.
- **Chunking Strategy (`RecursiveCharacterTextSplitter`):** Configurable chunk size (default `800` chars) and overlap (`150` chars) via UI sliders to balance context continuity and retrieval precision.
- **Local Dense Embeddings (`all-MiniLM-L6-v2`):** Runs locally (`384`-dimensional vectors) to eliminate embedding API latency and rate-limit bottlenecks on multi-page PDFs.
- **Vector Search with L2 Distance (`FAISS`):** Uses `similarity_search_with_score` to surface retrieval confidence (`High`, `Medium`, `Low`) alongside exact page excerpts.
- **Strict Grounding (`gemini-2.5-flash` via `v1beta`):** Low temperature (`0.1`) and explicit system constraints prevent outside-knowledge hallucination when answers are absent from the uploaded files.

## Project Structure

```text
02-intermediate-doc-qa-rag/
├── .streamlit/
│   └── config.toml      # Custom dark-slate UI theme
├── sample_docs/         # Sample PDFs/TXT for quick testing
├── app.py               # Streamlit chat UI, session state & telemetry
├── indexer.py           # Document parsing, FAISS indexing & Gemini QA
├── requirements.txt     # Python dependencies
└── README.md
