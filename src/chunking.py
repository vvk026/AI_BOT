import hashlib
from typing import Iterable, List


def split_text(text: str, chunk_size: int = 2800, chunk_overlap: int = 400) -> List[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    text = " ".join(text.split())
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - chunk_overlap
    return chunks


def chunk_pages(
    page_records: Iterable[dict],
    chunk_size: int = 2800,
    chunk_overlap: int = 400,
) -> List[dict]:
    chunks: List[dict] = []
    document_counters: dict[str, int] = {}

    for record in page_records:
        document_name = str(record["document_name"])
        page_number = int(record["page_number"])
        page_content = str(record["page_content"]).strip()
        if not page_content:
            continue

        for piece in split_text(page_content, chunk_size, chunk_overlap):
            counter = document_counters.get(document_name, 0) + 1
            document_counters[document_name] = counter
            chunk_id = f"chunk_{counter:03d}_{hashlib.sha1(document_name.encode()).hexdigest()[:6]}"
            chunks.append({
                "chunk_id": chunk_id,
                "document_name": document_name,
                "page_number": page_number,
                "content": piece,
            })
    return chunks
