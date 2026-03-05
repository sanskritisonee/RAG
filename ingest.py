from rag.config import CHUNK_SIZE, CHUNK_OVERLAP

def chunk_pages(pages, source: str):
    chunks = []
    chunk_id = 0

    for page in pages:
        text = page["text"]
        page_num = page["page"]

        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunks.append({
                "id": chunk_id,
                "text": text[start:end],
                "source": source,
                "page": page_num
            })
            chunk_id += 1
            start = end - CHUNK_OVERLAP

    return chunks
