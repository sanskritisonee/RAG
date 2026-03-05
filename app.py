import streamlit as st
import os
import subprocess
import time
import hashlib

from rag.vector_db import load_index, create_index, save_index, index_exists
from rag.retriever import retrieve
from rag.loader import load_pdf_with_pages
from rag.chunker import chunk_pages
from rag.embeddings import embed_texts
from rag.generator import generate_answer_stream


# -------------------- CACHE: VECTOR STORE --------------------
@st.cache_resource
def load_vector_store(doc_id: str):
    return load_index(doc_id)


# -------------------- CACHE: WARM UP LLM (TinyLlama) --------------------
@st.cache_resource
def warm_llm():
    subprocess.run(
        ["ollama", "run", "tinyllama"],
        input=b"Hello",
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

warm_llm()


# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="RAG Semantic Search", layout="wide")

st.title("Semantic Search with RAG")
st.write("Ask questions from your document and get accurate answers with page citations")


# -------------------- SIDEBAR: DOCUMENT UPLOAD --------------------
st.sidebar.header("Upload Document")

uploaded_file = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    os.makedirs("data/documents", exist_ok=True)

    file_bytes = uploaded_file.getbuffer()
    doc_id = hashlib.sha256(file_bytes).hexdigest()
    st.session_state.doc_id = doc_id
    st.session_state.doc_name = uploaded_file.name

    safe_name = uploaded_file.name.replace("/", "_").replace("\\", "_")
    file_path = os.path.join("data", "documents", f"{doc_id}_{safe_name}")
    if not os.path.exists(file_path):
        with open(file_path, "wb") as f:
            f.write(file_bytes)

    if index_exists(doc_id):
        st.sidebar.info("Document already indexed. Using cached index.")
    else:
        with st.spinner("Indexing document..."):
            pages = load_pdf_with_pages(file_path)
            chunks = chunk_pages(pages, source=uploaded_file.name)

            texts = [c["text"] for c in chunks]
            embeddings = embed_texts(texts)

            index = create_index(embeddings)
            save_index(index, chunks, doc_id)

            # clear cached FAISS index
            load_vector_store.clear()

        st.sidebar.success("Document indexed successfully")


# -------------------- LOAD VECTOR STORE (CACHED) --------------------
doc_id = st.session_state.get("doc_id")
if not doc_id:
    st.warning("Please upload a PDF to start.")
    st.stop()

try:
    index, metadata = load_vector_store(doc_id)
except Exception:
    st.warning("Failed to load index. Please re-upload the PDF.")
    st.stop()


# -------------------- QUERY INPUT --------------------
query = st.text_input("Enter your question", key="query")

if "last_query" not in st.session_state:
    st.session_state.last_query = None


# -------------------- ANSWER + CITATION ONLY (STREAMING) --------------------
if query and query != st.session_state.last_query:
    st.session_state.last_query = query

    retrieved_chunks = retrieve(query, index, metadata)

    st.subheader("Answer")
    answer_box = st.empty()
    full_answer = ""

    start = time.time()

    with st.spinner("Thinking..."):
        for token in generate_answer_stream(retrieved_chunks, query):
            full_answer += token
            answer_box.markdown(full_answer)

    response_time = time.time() - start

    # -------- Sources --------
    pages = sorted({c.get("page", "unknown") for c in retrieved_chunks})
    st.subheader("Sources")
    st.write(", ".join([f"page {p}" for p in pages]))

    st.caption(f"Response time: {response_time:.2f} seconds")
