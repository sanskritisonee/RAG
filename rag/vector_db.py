import faiss
import os
import pickle

VECTOR_ROOT = "vector_store"


def create_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index


def _index_paths(doc_id: str):
    folder = os.path.join(VECTOR_ROOT, doc_id)
    index_path = os.path.join(folder, "index.faiss")
    meta_path = os.path.join(folder, "metadata.pkl")
    return folder, index_path, meta_path


def index_exists(doc_id: str) -> bool:
    _, index_path, meta_path = _index_paths(doc_id)
    return os.path.exists(index_path) and os.path.exists(meta_path)


def save_index(index, metadata, doc_id: str):
    folder, index_path, meta_path = _index_paths(doc_id)
    os.makedirs(folder, exist_ok=True)
    faiss.write_index(index, index_path)
    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)


def load_index(doc_id: str):
    _, index_path, meta_path = _index_paths(doc_id)
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata
