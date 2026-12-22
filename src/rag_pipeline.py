import time
from typing import Iterable, Optional

import numpy as np

from config.settings import RELEVANCE_THRESHOLD
from src.groq_client import GroqClient
from src.schemas import RetrievedSource


class RAGPipeline:
    def __init__(
        self,
        vector_store,
        embedding_model,
        groq_client: GroqClient,
        threshold: float = RELEVANCE_THRESHOLD,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.groq_client = groq_client
        self.threshold = threshold

    def embed_question(self, question: str) -> np.ndarray:
        embedding = self.embedding_model.encode(
            [question.strip()],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embedding, dtype="float32")

    def answer(self, question: str, top_k: int = 4) -> dict:
        started = time.perf_counter()
        question = question.strip()
        if not question:
            return {
                "answer": "Please enter a question.",
                "retrieved_sources": [],
                "latency": time.perf_counter() - started,
                "refusal_status": True,
            }

        query_embedding = self.embed_question(question)
        retrieved = self.vector_store.search(query_embedding, top_k=top_k)
        relevant = [item for item in retrieved if float(item["score"]) >= self.threshold]

        if not relevant:
            latency = time.perf_counter() - started
            return {
                "answer": "I cannot answer this because the uploaded documents do not contain sufficiently relevant context.",
                "retrieved_sources": [],
                "latency": latency,
                "refusal_status": True,
            }

        context_parts = []
        sources = []
        for item in relevant:
            citation = (
                f"[Source: {item['document_name']}, Page: {item['page_number']}, "
                f"Chunk: {item['chunk_id']}]"
            )
            context_parts.append(f"{citation}\n{item['content']}")
            sources.append(RetrievedSource(
                chunk_id=str(item["chunk_id"]),
                document_name=str(item["document_name"]),
                page_number=int(item["page_number"]),
                content=str(item["content"]),
                score=float(item["score"]),
            ))

        context_text = "\n\n".join(context_parts)
        prompt = f"""You are an enterprise document question-answering system.

Answer the question only from the provided context.
Do not use general knowledge or infer facts not stated in the context.
If the answer is not supported by the context, say that the documents do not provide enough information.
Do not include inline citations or source markers; the interface displays retrieved sources separately.
Start with the direct answer. Use a short paragraph for simple questions and bullets for multiple facts.
Keep the answer concise and professional.

Question:
{question}

Context:
{context_text}
"""
        try:
            answer = self.groq_client.generate_text(prompt)
        except RuntimeError as exc:
            latency = time.perf_counter() - started
            return {
                "answer": str(exc),
                "retrieved_sources": [source.model_dump() for source in sources],
                "latency": latency,
                "refusal_status": False,
            }

        latency = time.perf_counter() - started
        return {
            "answer": answer,
            "retrieved_sources": [source.model_dump() for source in sources],
            "latency": latency,
            "refusal_status": False,
        }
