import os
import streamlit as st
from dotenv import load_dotenv
from indexer import parse_uploaded_docs, create_faiss_index, ask_document_assistant

load_dotenv()

st.set_page_config(page_title="DocQuery | Grounded RAG Engine", page_icon="📑", layout="wide")

# Session State Setup
for key, default in {
    "vector_db": None,
    "doc_stats": None,
    "chunk_count": 0,
    "chat_history": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# Sidebar: Ingestion & Retrieval Controls
with st.sidebar:
    st.title("📑 DocQuery Engine")
    st.caption("Local FAISS + Gemini Grounded Q&A")

    api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
    )

    files = st.file_uploader(
        "Upload Knowledge Base (PDF / TXT)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    with st.expander("⚙️ Retrieval Parameters"):
        chunk_size = st.slider("Chunk Size (chars)", 400, 1500, 800, step=100)
        chunk_overlap = st.slider("Chunk Overlap (chars)", 50, 300, 150, step=25)
        top_k = st.slider("Top-K Chunks Retrieved", 1, 6, 3)

    if st.button("Build Vector Index", type="primary", use_container_width=True):
        if not files:
            st.error("Upload at least one PDF or TXT file first.")
        else:
            with st.spinner("Parsing pages and indexing embeddings..."):
                try:
                    docs, stats = parse_uploaded_docs(files)
                    if not docs:
                        st.error("No extractable text found. Check if the PDF is scanned.")
                    else:
                        vdb, total_chunks = create_faiss_index(docs, chunk_size, chunk_overlap)
                        st.session_state.vector_db = vdb
                        st.session_state.doc_stats = stats
                        st.session_state.chunk_count = total_chunks
                        st.session_state.chat_history = []
                        st.success("Index built successfully!")
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")

    # Index Telemetry Card
    if st.session_state.doc_stats:
        st.divider()
        st.subheader("📊 Index Telemetry")
        col1, col2 = st.columns(2)
        col1.metric("Files", st.session_state.doc_stats["files"])
        col2.metric("Pages", st.session_state.doc_stats["pages"])
        col1.metric("Chunks", st.session_state.chunk_count)
        col2.metric("Embed Dim", "384d")

    if st.session_state.chat_history:
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

# Main Workspace
st.header("Grounded Document Assistant")

if st.session_state.vector_db is None:
    st.info("Upload your PDF or TXT files in the left panel and click **Build Vector Index** to start querying.")
else:
    # Render Past Chat Messages
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg:
                with st.expander(f"View {len(msg['sources'])} Retrieved Citations"):
                    for idx, src in enumerate(msg["sources"], start=1):
                        st.markdown(
                            f"**#{idx} — `{src['source']}` (Page {src['page']})** | "
                            f"Match: `{src['relevance']}` (L2 Distance: `{src['distance']}`)"
                        )
                        st.caption(src["text"])
                        st.divider()

    # Chat Input
    user_query = st.chat_input("Ask a question strictly from your uploaded documents...")

    if user_query:
        if not api_key.strip():
            st.error("Enter your Gemini API Key in the sidebar before querying.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            with st.chat_message("assistant"):
                with st.spinner("Searching vector index..."):
                    try:
                        answer, sources = ask_document_assistant(
                            query=user_query.strip(),
                            vector_db=st.session_state.vector_db,
                            api_key=api_key.strip(),
                            top_k=top_k,
                        )
                        st.markdown(answer)
                        with st.expander(f"View {len(sources)} Retrieved Citations"):
                            for idx, src in enumerate(sources, start=1):
                                st.markdown(
                                    f"**#{idx} — `{src['source']}` (Page {src['page']})** | "
                                    f"Match: `{src['relevance']}` (L2 Distance: `{src['distance']}`)"
                                )
                                st.caption(src["text"])
                                st.divider()

                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": answer, "sources": sources}
                        )
                    except Exception as exc:
                        st.error(f"Query failed: {exc}")