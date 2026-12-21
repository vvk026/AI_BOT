from pathlib import Path

import fitz
import pytest

from src.ingestion import extract_pdf_pages


def test_extract_pdf_pages_preserves_metadata(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Vendor payment terms due in thirty days.")
        pdf.save(pdf_path)

    records = extract_pdf_pages(pdf_path)
    assert len(records) == 1
    assert records[0]["document_name"] == "sample.pdf"
    assert records[0]["page_number"] == 1
    assert "payment terms" in records[0]["page_content"]


def test_empty_pdf_returns_no_page_records(tmp_path: Path) -> None:
    pdf_path = tmp_path / "empty.pdf"
    with fitz.open() as pdf:
        pdf.new_page()
        pdf.save(pdf_path)

    assert extract_pdf_pages(pdf_path) == []


def test_missing_pdf_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_pdf_pages(tmp_path / "missing.pdf")
