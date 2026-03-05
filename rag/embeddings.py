import streamlit as st
from sentence_transformers import SentenceTransformer
from rag.config import EMBEDDING_MODEL

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)

model = load_embedding_model()

def embed_texts(texts):
    return model.encode(texts, batch_size=32, show_progress_bar=False)
