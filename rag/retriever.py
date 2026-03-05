from rag.embeddings import model
from rag.config import TOP_K

def retrieve(query, index, metadata):
    query_vector = model.encode([query])
    distances, indices = index.search(query_vector, TOP_K * 2)

    seen_pages = set()
    results = []

    for idx in indices[0]:
        chunk = metadata[idx]

        # Safe access: fallback if page missing
        page = chunk.get("page", "unknown")

        if page not in seen_pages:
            results.append(chunk)
            seen_pages.add(page)

        if len(results) == TOP_K:
            break

    return results
