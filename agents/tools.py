"""
agents/tools.py

LangChain tool definitions for the RAG agent.

Three tools are exposed to the LangGraph ReAct agent:

  1. vector_search       — Query the ChromaDB vector store for relevant chunks
  2. scrape_and_ingest   — Scrape a URL and add it to the knowledge base
  3. list_indexed_sources — List all sources currently in the knowledge base

The @tool decorator makes these callable by the agent. The docstring of each
tool is critical — the LLM reads it to decide when and how to call the tool.

Note: Tools are defined as module-level functions. The ChromaStore instance
is initialized lazily on first use to avoid slow startup.
"""

from __future__ import annotations

import logging

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# Lazy-loaded ChromaStore singleton (initialized on first tool call)
_store = None


def _get_store():
    """Return the ChromaStore singleton, initializing it on first call."""
    global _store
    if _store is None:
        from vectorstore.chroma_store import ChromaStore
        _store = ChromaStore()
    return _store


# ---------------------------------------------------------------------------
# Tool 1: Vector Search
# ---------------------------------------------------------------------------

@tool
def vector_search(query: str, num_results: int = 5) -> str:
    """
    Search the gaming knowledge base for information relevant to a query.

    Use this tool whenever the user asks a question about souls-like games,
    including Elden Ring, Dark Souls, Bloodborne, Sekiro, Armored Core VI,
    Lies of P, or any other game in the knowledge base.

    Returns formatted text with relevant content snippets and their source URLs.
    Always use this tool FIRST before answering gaming questions.

    Args:
        query: The question or topic to search for (e.g., "Elden Ring bosses",
               "how to defeat Margit", "what is a Great Rune").
        num_results: Number of results to retrieve (default 5, max 10).
    """
    store = _get_store()
    num_results = min(max(1, num_results), 10)  # Clamp between 1 and 10

    logger.info("Vector search: query='%s', k=%d", query, num_results)

    results = store.query(query, k=num_results)

    if not results:
        return (
            "No relevant information found in the knowledge base for this query. "
            "The knowledge base may not contain information about this topic yet. "
            "Try using scrape_and_ingest to add relevant pages first."
        )

    # Format results for the LLM to read
    output_parts = [f"Found {len(results)} relevant chunks:\n"]
    for i, result in enumerate(results, 1):
        output_parts.append(
            f"--- Result {i} ---\n"
            f"Source: {result.source_url}\n"
            f"Title: {result.title}\n"
            f"Relevance: {result.relevance_score:.3f}\n"
            f"Content:\n{result.content}\n"
        )

    return "\n".join(output_parts)


# ---------------------------------------------------------------------------
# Tool 2: Scrape and Ingest
# ---------------------------------------------------------------------------

@tool
def scrape_and_ingest(url: str) -> str:
    """
    Scrape a gaming website URL and add its content to the knowledge base.

    Use this tool when:
    - The user provides a URL and asks to scrape or add it
    - The user says "learn about [URL]" or "add this page"
    - A query fails because the knowledge base lacks information

    Supports official game pages (e.g., bandainamcoent.eu) and wiki pages
    (e.g., fextralife.com wikis). The scraper handles JavaScript-rendered
    pages and extracts clean text automatically.

    Args:
        url: The full URL to scrape (must include https://).
             Example: "https://en.bandainamcoent.eu/elden-ring/elden-ring"
    """
    from scraper.web_scraper import scrape_url_sync

    logger.info("Scraping and ingesting URL: %s", url)

    # Scrape the page
    result = scrape_url_sync(url)

    if not result.success:
        return (
            f"Failed to scrape {url}.\n"
            f"Error: {result.error}\n"
            "Please check the URL and try again. Some sites may block automated access."
        )

    doc = result.document
    store = _get_store()

    # Add to vector store
    chunks_added = store.add_document(
        content=doc.content,
        url=doc.url,
        title=doc.title,
        scraped_at=doc.scraped_at,
    )

    return (
        f"Successfully scraped and indexed '{doc.title}'.\n"
        f"URL: {doc.url}\n"
        f"Words extracted: {doc.word_count:,}\n"
        f"Chunks stored: {chunks_added}\n"
        f"The knowledge base now contains information from this page. "
        f"You can now search for content from this source."
    )


# ---------------------------------------------------------------------------
# Tool 3: List Indexed Sources
# ---------------------------------------------------------------------------

@tool
def list_indexed_sources() -> str:
    """
    List all gaming websites and pages currently indexed in the knowledge base.

    Use this tool when:
    - The user asks "what do you know?" or "what sources do you have?"
    - The user wants to see what games are covered
    - Before answering, to understand what information is available

    Returns a formatted list of all source URLs with their titles, chunk counts,
    and when they were scraped.
    """
    store = _get_store()
    sources = store.list_sources()
    stats = store.get_stats()

    if not sources:
        return (
            "The knowledge base is empty. No gaming content has been indexed yet.\n"
            "Use scrape_and_ingest to add game pages, or use the sidebar presets "
            "in the UI to scrape popular souls-like game wikis."
        )

    lines = [
        f"Knowledge Base Contents ({stats['total_chunks']} total chunks from "
        f"{stats['total_sources']} sources):\n"
    ]

    for i, source in enumerate(sources, 1):
        lines.append(
            f"{i}. {source['title']}\n"
            f"   URL: {source['url']}\n"
            f"   Chunks: {source['chunks']} | Scraped: {source['scraped_at'][:10]}\n"
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Export all tools as a list for the agent
# ---------------------------------------------------------------------------

ALL_TOOLS = [vector_search, scrape_and_ingest, list_indexed_sources]
