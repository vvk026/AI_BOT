from typing import Iterable, List

import numpy as np
from sentence_transformers import SentenceTransformer

import streamlit as st


@st.cache_resource(show_spinner=False)
def load_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_texts(
    texts: Iterable[str],
    model: SentenceTransformer,
) -> np.ndarray:
    text_list = [text.strip() for text in texts if text and text.strip()]
    if not text_list:
        return np.empty((0, 384), dtype="float32")

    embeddings = model.encode(
        text_list,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return np.asarray(embeddings, dtype="float32")
