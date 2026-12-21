from pathlib import Path
from typing import Iterable, List, Optional

import faiss
import numpy as np


class FaissVectorStore:
    def __init__(self, embedding_dimension: int = 384) -> None:
        self.embedding_dimension = embedding_dimension
        self.index = faiss.IndexFlatIP(embedding_dimension)
        self.chunks: List[dict] = []
        self.indexed_documents: set[str] = set()

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def add(
        self,
        chunks: Iterable[dict],
        embeddings: np.ndarray,
        avoid_duplicates: bool = True,
    ) -> int:
        chunk_list = list(chunks)
        if not chunk_list:
            return 0

        if avoid_duplicates:
            new_chunks: List[dict] = []
            new_embeddings: List[np.ndarray] = []
            for chunk, embedding in zip(chunk_list, embeddings):
                document_name = str(chunk["document_name"])
                chunk_id = str(chunk["chunk_id"])
                if any(existing["chunk_id"] == chunk_id for existing in self.chunks):
                    continue
                if document_name in self.indexed_documents:
                    continue
                new_chunks.append(chunk)
                new_embeddings.append(embedding)
        else:
            new_chunks = chunk_list
            new_embeddings = list(embeddings)

        if not new_chunks:
            return 0

        matrix = np.asarray(new_embeddings, dtype="float32")
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        faiss.normalize_L2(matrix)
        self.index.add(matrix)
        self.chunks.extend(new_chunks)
        self.indexed_documents.update(str(chunk["document_name"]) for chunk in new_chunks)
        return len(new_chunks)

    def rebuild(
        self,
        chunks: Iterable[dict],
        embeddings: np.ndarray,
    ) -> None:
        self.index = faiss.IndexFlatIP(self.embedding_dimension)
        self.chunks = []
        self.indexed_documents = set()
        if not chunks:
            return
        chunk_list = list(chunks)
        matrix = np.asarray(embeddings, dtype="float32")
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        faiss.normalize_L2(matrix)
        self.index.add(matrix)
        self.chunks = chunk_list
        self.indexed_documents = {str(chunk["document_name"]) for chunk in chunk_list}

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 4,
    ) -> List[dict]:
        if self.index.ntotal == 0:
            return []
        matrix = np.asarray(query_embedding, dtype="float32")
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        faiss.normalize_L2(matrix)
        k = min(max(top_k, 1), self.index.ntotal)
        scores, indices = self.index.search(matrix, k)
        results: List[dict] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0 or index >= len(self.chunks):
                continue
            chunk = dict(self.chunks[index])
            chunk["score"] = float(score)
            results.append(chunk)
        return results
