from pypdf import PdfReader

def load_pdf_with_pages(path: str):
    reader = PdfReader(path)
    pages = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text:
            pages.append({
                "page": page_num,
                "text": text
            })

    return pages
