import numpy as np

from src.chunking import chunk_pages
from src.vector_store import FaissVectorStore


def test_chunk_generation_and_metadata() -> None:
    records = [{
        "document_name": "vendor_agreement.pdf",
        "page_number": 2,
        "page_content": "Payment is due within thirty days after verified receipt.",
    }]
    chunks = chunk_pages(records)
    assert len(chunks) == 1
    assert chunks[0]["document_name"] == "vendor_agreement.pdf"
    assert chunks[0]["page_number"] == 2
    assert chunks[0]["chunk_id"]


def test_vector_retrieval_returns_expected_document() -> None:
    chunks = [
        {
            "chunk_id": "chunk_001",
            "document_name": "vendor_agreement.pdf",
            "page_number": 2,
            "content": "Vendor payment deadline is thirty days.",
        },
        {
            "chunk_id": "chunk_002",
            "document_name": "refund_policy.pdf",
            "page_number": 1,
            "content": "Refund requests must be submitted within fourteen days.",
        },
    ]
    embeddings = np.asarray([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype="float32")
    store = FaissVectorStore(embedding_dimension=3)
    store.rebuild(chunks, embeddings)
    results = store.search(np.asarray([[0.9, 0.1, 0.0]], dtype="float32"), top_k=2)
    assert results
    assert results[0]["document_name"] == "vendor_agreement.pdf"
