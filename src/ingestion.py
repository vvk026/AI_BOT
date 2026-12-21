from pathlib import Path
from typing import Iterable, List, Union

import pymupdf as fitz


def extract_pdf_pages(pdf_path: Union[str, Path]) -> List[dict]:
    """Extract one PDF into clean page-level records."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")

    records: List[dict] = []
    try:
        with fitz.open(path) as pdf:
            if pdf.page_count == 0:
                return records
            for index in range(pdf.page_count):
                page = pdf[index]
                content = " ".join(page.get_text("text").split())
                if content:
                    records.append({
                        "document_name": path.name,
                        "page_number": index + 1,
                        "page_content": content,
                    })
    except Exception as exc:
        raise RuntimeError(f"Could not read PDF '{path.name}': {exc}") from exc
    return records


def ingest_documents(paths: Iterable[Union[str, Path]]) -> List[dict]:
    records: List[dict] = []
    for path in paths:
        records.extend(extract_pdf_pages(path))
    return records
