import asyncio
import sys
from scraper.web_scraper import scrape_url
from vectorstore.chroma_store import ChromaStore
from agents.rag_agent import create_agent

async def main():
    print("--- E2E RAG Pipeline Test ---")
    url = "https://quotes.toscrape.com/"
    print(f"1. Scraping URL: {url}")
    result = await scrape_url(url)
    if not result.success:
        print(f"Scraping failed: {result.error}")
        sys.exit(1)
    
    doc = result.document
    print(f"Scrape successful! Title: {doc.title}, Word count: {doc.word_count}")

    print("\n2. Initializing ChromaStore and adding document...")
    store = ChromaStore()
    chunks = store.add_document(
        content=doc.content,
        url=doc.url,
        title=doc.title,
        scraped_at=doc.scraped_at
    )
    print(f"Indexing successful! Created {chunks} chunks.")

    print("\n3. Querying the Vector Database directly...")
    query_results = store.query("Einstein")
    print(f"Found {len(query_results)} matches for 'Einstein':")
    for r in query_results[:2]:
        print(f"- Chunk index: {r.chunk_index}, Relevance: {r.relevance_score}")
        print(f"  Content snippet: {r.content[:150]}...")

    print("\n4. Initializing Agent and querying...")
    agent = create_agent(provider="ollama", model="qwen3.5:latest")
    response = agent.invoke("What are some quotes on quotes.toscrape.com about Einstein?")
    print("\nAgent Response:")
    print(response)

if __name__ == "__main__":
    asyncio.run(main())
