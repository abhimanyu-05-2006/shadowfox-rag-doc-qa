from typing import List, Tuple
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from google import genai
from google.genai import types

EMBEDDINGS = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def parse_uploaded_docs(uploaded_files) -> Tuple[List[Document], dict]:
    """Parses PDF and TXT files into LangChain Documents with page-level metadata."""
    raw_docs = []
    stats = {"files": len(uploaded_files), "pages": 0, "chars": 0}

    for uploaded_file in uploaded_files:
        ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
        if ext == "pdf":
            reader = PdfReader(uploaded_file)
            stats["pages"] += len(reader.pages)
            for page_idx, page in enumerate(reader.pages, start=1):
                content = (page.extract_text() or "").strip()
                if content:
                    stats["chars"] += len(content)
                    raw_docs.append(
                        Document(
                            page_content=content,
                            metadata={"source": uploaded_file.name, "page": page_idx},
                        )
                    )
        elif ext == "txt":
            content = uploaded_file.read().decode("utf-8", errors="ignore").strip()
            if content:
                stats["pages"] += 1
                stats["chars"] += len(content)
                raw_docs.append(
                    Document(
                        page_content=content,
                        metadata={"source": uploaded_file.name, "page": 1},
                    )
                )

    return raw_docs, stats


def create_faiss_index(raw_docs: List[Document], chunk_size: int = 800, overlap: int = 150):
    """Splits documents while preserving file/page metadata and builds a FAISS index."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    if not chunks:
        return None, 0

    vector_db = FAISS.from_documents(chunks, EMBEDDINGS)
    return vector_db, len(chunks)


def ask_document_assistant(query: str, vector_db, api_key: str, top_k: int = 3):
    """Runs similarity search with L2 distance scores and generates a cited answer."""
    results_with_scores = vector_db.similarity_search_with_score(query, k=top_k)

    formatted_contexts = []
    sources_meta = []

    for doc, score in results_with_scores:
        src = doc.metadata.get("source", "Unknown")
        pg = doc.metadata.get("page", "?")
        relevance = "High" if score < 1.0 else ("Medium" if score < 1.4 else "Low")

        formatted_contexts.append(f"[{src} - Page {pg}]\n{doc.page_content}")
        sources_meta.append({
            "source": src,
            "page": pg,
            "distance": round(float(score), 3),
            "relevance": relevance,
            "text": doc.page_content,
        })

    context_payload = "\n\n---\n\n".join(formatted_contexts)

    prompt = f"""You are a strict document analysis assistant. Answer the question using ONLY the context excerpts provided below.
Rules:
1. Do not use external knowledge or guess missing facts.
2. Always cite the exact file name and page number in brackets, e.g., [report.pdf - Page 2].
3. If the provided context does not contain the answer, state clearly: "The uploaded documents do not contain information to answer this."

CONTEXT EXCERPTS:
{context_payload}

USER QUESTION:
{query}

ANSWER:"""

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.1),
    )

    return response.text, sources_meta
