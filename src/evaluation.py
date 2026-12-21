from typing import List


EVALUATION_TESTS = [
    {"question": "What is the vendor payment deadline?", "expected_source": "vendor_agreement.pdf"},
    {"question": "What are the termination conditions?", "expected_source": "vendor_agreement.pdf"},
    {"question": "What is the service response time?", "expected_source": "service_contract.pdf"},
    {"question": "Under what conditions can customers request refunds?", "expected_source": "refund_policy.pdf"},
    {"question": "How long does a refund take to process?", "expected_source": "refund_policy.pdf"},
]


def run_evaluation(vector_store, embedding_model) -> dict:
    results: List[dict] = []
    for test in EVALUATION_TESTS:
        question_embedding = embedding_model.encode(
            [test["question"]],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        retrieved = vector_store.search(question_embedding, top_k=3)
        actual_sources = list(dict.fromkeys(item["document_name"] for item in retrieved))
        chunk_ids = [item["chunk_id"] for item in retrieved]
        passed = test["expected_source"] in actual_sources
        results.append({
            "question": test["question"],
            "expected_source": test["expected_source"],
            "actual_sources": actual_sources,
            "chunk_ids": chunk_ids,
            "status": "PASS" if passed else "FAIL",
        })

    passed_count = sum(result["status"] == "PASS" for result in results)
    accuracy = (passed_count / len(results) * 100.0) if results else 0.0
    return {"results": results, "accuracy": accuracy}
