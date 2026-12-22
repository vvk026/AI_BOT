import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load workspace settings, then let project-specific settings override them.
load_dotenv(PROJECT_ROOT.parent / ".env")
load_dotenv(PROJECT_ROOT / ".env", override=True)


def get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read a setting from Streamlit secrets when available, then environment."""
    try:
        import streamlit as st

        if name in st.secrets:
            value = st.secrets[name]
            if value:
                return str(value)
    except Exception:
        pass
    return os.getenv(name, default)


GROK_API_KEY = get_secret("GROK_API_KEY")
GROK_MODEL = get_secret("GROK_MODEL", "openai/gpt-oss-120b") or "openai/gpt-oss-120b"
CHUNK_SIZE = int(get_secret("CHUNK_SIZE", "2800") or "2800")
CHUNK_OVERLAP = int(get_secret("CHUNK_OVERLAP", "400") or "400")
RETRIEVAL_TOP_K = int(get_secret("RETRIEVAL_TOP_K", "4") or "4")
RELEVANCE_THRESHOLD = float(get_secret("RELEVANCE_THRESHOLD", "0.28") or "0.28")
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
