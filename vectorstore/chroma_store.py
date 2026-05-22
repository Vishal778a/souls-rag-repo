"""
vectorstore/chroma_store.py

ChromaDB vector store wrapper for the Agentic RAG System.

Responsibilities:
  - Initialize and persist a ChromaDB collection to disk
  - Accept scraped documents, split them into chunks, embed, and store
  - Query the collection for semantically similar chunks
  - Track source metadata (URL, title, timestamp) per chunk
  - Expose helper methods for the agent's list_sources and delete_source tools

Text Splitting Strategy:
  - chunk_size=500 characters — appropriate for gaming content (lore, mechanics, descriptions)
  - chunk_overlap=50 characters — prevents losing context at chunk boundaries
  - Separators: paragraph breaks → line breaks → sentences → words
  - Each chunk is stored with metadata: source_url, title, chunk_index, scraped_at
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

import config
from embeddings.embedding_manager import get_embedding_model

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class QueryResult:
    """A single retrieved chunk from the vector store."""
    content: str
    source_url: str
    title: str
    chunk_index: int
    scraped_at: str
    relevance_score: float  # Lower = more similar (L2 distance)


# ---------------------------------------------------------------------------
# Text Splitter (module-level singleton)
# ---------------------------------------------------------------------------

_text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " ", ""],
    length_function=len,
)


# ---------------------------------------------------------------------------
# ChromaStore
# ---------------------------------------------------------------------------

class ChromaStore:
    """
    Wrapper around a persistent ChromaDB collection.

    Usage:
        store = ChromaStore()
        store.add_document(content="...", url="...", title="...")
        results = store.query("What is Elden Ring?")
    """

    def __init__(self) -> None:
        self._embeddings = get_embedding_model()
        self._vector_store: Chroma | None = None
        self._initialize()

    def _initialize(self) -> None:
        """Open (or create) the persistent ChromaDB collection."""
        logger.info(
            "Initializing ChromaDB at '%s', collection='%s'",
            config.CHROMA_PERSIST_DIR,
            config.CHROMA_COLLECTION_NAME,
        )
        self._vector_store = Chroma(
            collection_name=config.CHROMA_COLLECTION_NAME,
            embedding_function=self._embeddings,
            persist_directory=config.CHROMA_PERSIST_DIR,
        )
        logger.info(
            "ChromaDB ready. Documents in collection: %d",
            self.count(),
        )

    # ------------------------------------------------------------------
    # Write Operations
    # ------------------------------------------------------------------

    def add_document(
        self,
        content: str,
        url: str,
        title: str,
        scraped_at: str,
    ) -> int:
        """
        Chunk, embed, and store a scraped document.

        Args:
            content:    The clean text/markdown content of the scraped page.
            url:        The source URL (stored as metadata for attribution).
            title:      The page title (stored as metadata).
            scraped_at: ISO 8601 timestamp of when the page was scraped.

        Returns:
            Number of chunks created and stored.
        """
        if not content or not content.strip():
            logger.warning("Skipping empty document from URL: %s", url)
            return 0

        # Split into chunks
        chunks = _text_splitter.split_text(content)
        if not chunks:
            return 0

        logger.info("Splitting '%s' into %d chunks.", title, len(chunks))

        # Build LangChain Document objects with metadata
        from langchain_core.documents import Document

        documents = [
            Document(
                page_content=chunk,
                metadata={
                    "source_url": url,
                    "title": title,
                    "chunk_index": i,
                    "scraped_at": scraped_at,
                },
            )
            for i, chunk in enumerate(chunks)
        ]

        # Generate stable IDs: url + chunk_index (prevents re-adding same content)
        ids = [f"{url}::chunk::{i}" for i in range(len(chunks))]

        # Delete existing chunks for this URL before re-adding (handles re-scrapes)
        self._delete_by_url(url)

        # Add to ChromaDB
        self._vector_store.add_documents(documents=documents, ids=ids)
        logger.info("Stored %d chunks from '%s'.", len(chunks), url)
        return len(chunks)

    def _delete_by_url(self, url: str) -> None:
        """Remove all chunks associated with a source URL (for re-scrape support)."""
        try:
            # Access the underlying chromadb client for direct deletion
            collection = self._vector_store._collection
            # Find all chunks with this source_url
            existing = collection.get(where={"source_url": url})
            if existing["ids"]:
                collection.delete(ids=existing["ids"])
                logger.info("Deleted %d existing chunks for URL: %s", len(existing["ids"]), url)
        except Exception as e:
            # Non-fatal: old chunks will just coexist
            logger.debug("Could not delete existing chunks for %s: %s", url, e)

    # ------------------------------------------------------------------
    # Read Operations
    # ------------------------------------------------------------------

    def query(self, question: str, k: int = 5) -> list[QueryResult]:
        """
        Find the most semantically similar chunks to the given question.

        Args:
            question: The user's query text.
            k:        Number of results to return (default 5).

        Returns:
            List of QueryResult objects sorted by relevance (most similar first).
        """
        if not question or not question.strip():
            return []

        # similarity_search_with_relevance_scores returns (Document, score) tuples
        results = self._vector_store.similarity_search_with_relevance_scores(
            query=question,
            k=k,
        )

        query_results = []
        for doc, score in results:
            meta = doc.metadata
            query_results.append(
                QueryResult(
                    content=doc.page_content,
                    source_url=meta.get("source_url", "Unknown"),
                    title=meta.get("title", "Unknown"),
                    chunk_index=meta.get("chunk_index", 0),
                    scraped_at=meta.get("scraped_at", ""),
                    relevance_score=round(float(score), 4),
                )
            )

        return query_results

    # ------------------------------------------------------------------
    # Metadata & Stats
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Return total number of chunks stored in the collection."""
        try:
            return self._vector_store._collection.count()
        except Exception:
            return 0

    def list_sources(self) -> list[dict]:
        """
        Return a list of all unique source URLs in the collection,
        with chunk counts per source.

        Returns:
            List of dicts: [{"url": ..., "title": ..., "chunks": ..., "scraped_at": ...}]
        """
        try:
            collection = self._vector_store._collection
            # Fetch all metadata (no embeddings needed)
            all_data = collection.get(include=["metadatas"])
            metadatas = all_data.get("metadatas", [])

            # Group by source_url
            sources: dict[str, dict] = {}
            for meta in metadatas:
                url = meta.get("source_url", "Unknown")
                if url not in sources:
                    sources[url] = {
                        "url": url,
                        "title": meta.get("title", "Unknown"),
                        "chunks": 0,
                        "scraped_at": meta.get("scraped_at", ""),
                    }
                sources[url]["chunks"] += 1

            return list(sources.values())
        except Exception as e:
            logger.error("Failed to list sources: %s", e)
            return []

    def delete_source(self, url: str) -> int:
        """
        Remove all chunks from a specific source URL.

        Returns:
            Number of chunks deleted.
        """
        try:
            collection = self._vector_store._collection
            existing = collection.get(where={"source_url": url})
            count = len(existing["ids"])
            if count > 0:
                collection.delete(ids=existing["ids"])
                logger.info("Deleted %d chunks for source: %s", count, url)
            return count
        except Exception as e:
            logger.error("Failed to delete source %s: %s", url, e)
            return 0

    def get_stats(self) -> dict:
        """Return summary statistics for the Streamlit UI."""
        sources = self.list_sources()
        return {
            "total_chunks": self.count(),
            "total_sources": len(sources),
            "collection_name": config.CHROMA_COLLECTION_NAME,
            "persist_dir": config.CHROMA_PERSIST_DIR,
        }
