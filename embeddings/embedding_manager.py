"""
embeddings/embedding_manager.py

Embedding model factory for the Agentic RAG System.

Currently supports local embeddings via sentence-transformers (no API key needed).
Returns a LangChain-compatible embedding object that ChromaDB can use directly.

Model: sentence-transformers/all-MiniLM-L6-v2
  - 384-dimensional dense vectors
  - Runs entirely on CPU (no GPU required)
  - Downloads ~80MB on first use, then cached locally in ~/.cache/huggingface/
  - Fast inference: ~100ms per batch on CPU
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

import config

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings


@lru_cache(maxsize=1)
def get_embedding_model() -> "Embeddings":
    """
    Return a cached LangChain-compatible embedding model.

    The model is loaded once and reused across all calls (via lru_cache).
    This prevents the ~2-second model load time from affecting every query.

    Returns:
        HuggingFaceEmbeddings instance wrapping all-MiniLM-L6-v2.

    Raises:
        ImportError: If sentence-transformers is not installed.
        RuntimeError: If the model fails to load.
    """
    provider = config.EMBEDDING_PROVIDER.lower()

    if provider == "local":
        return _load_local_embeddings()
    else:
        # Future: could add openai/gemini embeddings here
        logger.warning(
            "Unknown embedding provider '%s'. Falling back to local.", provider
        )
        return _load_local_embeddings()


def _load_local_embeddings() -> "Embeddings":
    """
    Load the local sentence-transformers embedding model.

    Uses HuggingFaceEmbeddings from langchain-community which wraps
    the sentence-transformers library. The model is downloaded from
    HuggingFace Hub on first use and cached at ~/.cache/huggingface/.
    """
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    except ImportError as e:
        raise ImportError(
            "sentence-transformers is required for local embeddings. "
            "Run: pip install sentence-transformers langchain-community"
        ) from e

    model_name = config.LOCAL_EMBEDDING_MODEL
    logger.info("Loading local embedding model: %s", model_name)

    # model_kwargs: device="cpu" ensures it runs on CPU even if CUDA is available
    # encode_kwargs: normalize_embeddings=True improves cosine similarity quality
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    logger.info("Embedding model loaded successfully (384-dimensional vectors).")
    return embeddings


def get_embedding_info() -> dict:
    """Return metadata about the current embedding configuration."""
    return {
        "provider": config.EMBEDDING_PROVIDER,
        "model": config.LOCAL_EMBEDDING_MODEL,
        "dimensions": 384,
        "requires_api_key": False,
        "device": "cpu",
    }
