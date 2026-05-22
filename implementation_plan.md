# Agentic RAG System — Local Gaming Knowledge Base

Build a fully local Agentic RAG system that scrapes gaming websites (e.g., Elden Ring), stores content in a vector database, and answers user queries using any LLM (local via Ollama or cloud-based).

---

## User Review Required

> [!IMPORTANT]
> **LLM Provider Choice**: The system will support three LLM backends. You need at least one configured:
> - **Ollama** (fully local, free) — requires Ollama installed on your machine with a model pulled (e.g., `ollama pull llama3.1`)
> - **OpenAI** (cloud) — requires an `OPENAI_API_KEY`
> - **Google Gemini** (cloud) — requires a `GOOGLE_API_KEY`

> [!IMPORTANT]
> **Embedding Model Choice**: For local-only operation, we use `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, runs on CPU, no API key needed). If you prefer cloud embeddings (OpenAI's `text-embedding-3-small`), let me know.

> [!WARNING]
> **Web Scraping Ethics**: The scraper will respect `robots.txt` and include configurable delays between requests. Some gaming websites use anti-bot protections (Cloudflare, etc.). The system uses Crawl4AI with Playwright for JavaScript-rendered content, which handles most cases, but heavily protected sites may require manual intervention.

---

## Open Questions

> [!IMPORTANT]
> 1. **Do you have Ollama already installed?** If not, I will include installation instructions. You can download it from [ollama.com](https://ollama.com/).
> 2. **Which Ollama model do you prefer?** Recommended: `llama3.1` (8B) for lower RAM, or `qwen3` for better reasoning. The system will work with any Ollama model.
> 3. **Do you want cloud LLM support (OpenAI/Gemini) in the initial build, or just Ollama?** The architecture supports both, but I want to know which to prioritize.
> 4. **Any specific gaming websites beyond the Elden Ring page?** The scraper is designed to be generic, but knowing targets helps test properly.

---

## Architecture Overview

```mermaid
graph TB
    subgraph "User Interface"
        UI["Streamlit Chat UI<br/>st.chat_message / st.chat_input"]
    end

    subgraph "Agent Layer (LangGraph)"
        AGENT["ReAct Agent<br/>Reasoning + Tool Calling"]
        T1["Tool: vector_search<br/>Query ChromaDB"]
        T2["Tool: web_scraper<br/>Scrape & Ingest URLs"]
        T3["Tool: list_sources<br/>Show indexed sources"]
    end

    subgraph "RAG Pipeline"
        EMBED["Embedding Model<br/>all-MiniLM-L6-v2 (local)<br/>or OpenAI embeddings"]
        SPLIT["Text Splitter<br/>RecursiveCharacterTextSplitter<br/>chunk=500, overlap=50"]
        VDB["ChromaDB<br/>Local persistent storage"]
    end

    subgraph "Web Scraping"
        CRAWL["Crawl4AI<br/>Playwright-based async scraper"]
        CLEAN["Content Cleaner<br/>HTML → Markdown → Chunks"]
    end

    subgraph "LLM Backends"
        OLLAMA["Ollama (Local)<br/>localhost:11434/v1<br/>llama3.1, qwen3, etc."]
        OPENAI["OpenAI (Cloud)<br/>gpt-4o, gpt-4o-mini"]
        GEMINI["Google Gemini (Cloud)<br/>gemini-2.0-flash"]
    end

    UI --> AGENT
    AGENT --> T1
    AGENT --> T2
    AGENT --> T3
    T1 --> VDB
    T2 --> CRAWL
    CRAWL --> CLEAN
    CLEAN --> SPLIT
    SPLIT --> EMBED
    EMBED --> VDB
    AGENT --> OLLAMA
    AGENT --> OPENAI
    AGENT --> GEMINI
```

---

## Technology Stack (Verified)

| Component | Technology | Version / Notes |
|:---|:---|:---|
| **Language** | Python | 3.11 or 3.12 (recommended for stability) |
| **Vector DB** | ChromaDB | Latest stable (~1.5.x), local persistent mode |
| **Agent Framework** | LangGraph + LangChain | Modular packages (`langchain`, `langchain-core`, `langgraph`) |
| **Web Scraping** | Crawl4AI | Playwright-based, async, LLM-ready Markdown output |
| **Local LLM** | Ollama | OpenAI-compatible API at `localhost:11434/v1` |
| **Cloud LLMs** | OpenAI / Google Gemini | Via `langchain-openai`, `langchain-google-genai` |
| **Embeddings (Local)** | sentence-transformers | `all-MiniLM-L6-v2`, 384 dimensions, CPU-only |
| **Text Splitting** | LangChain | `RecursiveCharacterTextSplitter` (chunk=500, overlap=50) |
| **UI** | Streamlit | Chat interface with `st.chat_message`, `st.chat_input` |
| **Config** | python-dotenv | `.env` file for API keys and settings |

---

## Proposed Changes

### Project Structure

```
f:\AI\AntiGravity_Projects\Agentic_RAG_System\
├── .env.example                  # Template for environment variables
├── .gitignore                    # Ignore .env, __pycache__, chroma_db, etc.
├── requirements.txt              # All Python dependencies with versions
├── README.md                     # Setup and usage instructions
├── config.py                     # Centralized configuration (loads .env)
├── app.py                        # Streamlit UI entry point
├── scraper/
│   ├── __init__.py
│   └── web_scraper.py            # Crawl4AI-based scraping + cleaning
├── vectorstore/
│   ├── __init__.py
│   └── chroma_store.py           # ChromaDB wrapper (create, add, query)
├── embeddings/
│   ├── __init__.py
│   └── embedding_manager.py      # Embedding model factory (local/cloud)
├── llm/
│   ├── __init__.py
│   └── llm_factory.py            # LLM provider factory (Ollama/OpenAI/Gemini)
├── agents/
│   ├── __init__.py
│   ├── tools.py                  # Agent tools (vector_search, web_scraper, list_sources)
│   └── rag_agent.py              # LangGraph ReAct agent with tools
├── chroma_db/                    # Auto-created: ChromaDB persistent storage
└── logs/                         # Auto-created: scraping & query logs
```

---

### Configuration & Setup

#### [NEW] [.env.example](file:///f:/AI/AntiGravity_Projects/Agentic_RAG_System/.env.example)
Environment variable template. Users copy to `.env` and fill in their keys.
```
# LLM Provider: "ollama", "openai", or "gemini"
LLM_PROVIDER=ollama

# Ollama settings (for local LLM)
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=llama3.1

# OpenAI settings (optional, for cloud LLM)
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini

# Google Gemini settings (optional, for cloud LLM)
GOOGLE_API_KEY=
GEMINI_MODEL=gemini-2.0-flash

# Embedding settings
EMBEDDING_PROVIDER=local
# local = sentence-transformers/all-MiniLM-L6-v2 (no API key needed)
# openai = OpenAI text-embedding-3-small (requires OPENAI_API_KEY)

# ChromaDB
CHROMA_PERSIST_DIR=./chroma_db
CHROMA_COLLECTION_NAME=gaming_knowledge

# Scraping
SCRAPE_DELAY_SECONDS=2
MAX_PAGES_PER_DOMAIN=50
```

#### [NEW] [config.py](file:///f:/AI/AntiGravity_Projects/Agentic_RAG_System/config.py)
Loads `.env` and exposes typed configuration. Uses `python-dotenv` to read environment variables. Validates that required keys exist for the selected provider. No defaults for API keys — forces explicit configuration.

#### [NEW] [requirements.txt](file:///f:/AI/AntiGravity_Projects/Agentic_RAG_System/requirements.txt)
Pinned dependencies:
```
# Core
langchain>=0.3.0
langchain-core>=0.3.0
langchain-community>=0.3.0
langgraph>=0.2.0

# LLM Providers
langchain-openai>=0.2.0
langchain-google-genai>=2.0.0

# Vector Store
chromadb>=1.0.0
langchain-chroma>=0.2.0

# Embeddings (local)
sentence-transformers>=3.0.0

# Web Scraping
crawl4ai>=0.4.0

# UI
streamlit>=1.38.0

# Config
python-dotenv>=1.0.0

# Utilities
beautifulsoup4>=4.12.0
```

#### [NEW] [.gitignore](file:///f:/AI/AntiGravity_Projects/Agentic_RAG_System/.gitignore)
Ignores `.env`, `__pycache__`, `chroma_db/`, `logs/`, `.venv/`, etc.

---

### Web Scraping Component

#### [NEW] [scraper/web_scraper.py](file:///f:/AI/AntiGravity_Projects/Agentic_RAG_System/scraper/web_scraper.py)

**Responsibilities:**
1. Accept a URL or list of URLs
2. Use Crawl4AI's `AsyncWebCrawler` with Playwright to render JavaScript-heavy gaming pages
3. Extract clean Markdown content (Crawl4AI does this natively — strips nav, footer, ads)
4. Optionally crawl internal links up to a configurable depth
5. Return structured `ScrapedDocument` objects with metadata (URL, title, scrape timestamp)

**Key implementation details:**
- Uses `async`/`await` pattern with Crawl4AI's `AsyncWebCrawler`
- Configurable delay between requests (`SCRAPE_DELAY_SECONDS` from config)
- Respects `MAX_PAGES_PER_DOMAIN` limit
- Stores raw markdown alongside metadata
- Handles errors gracefully — logs failures, continues with remaining URLs
- Includes a `robots.txt` checker before scraping

**Data model:**
```python
@dataclass
class ScrapedDocument:
    url: str
    title: str
    content: str          # Clean markdown text
    scraped_at: str       # ISO timestamp
    word_count: int
```

---

### Embedding Component

#### [NEW] [embeddings/embedding_manager.py](file:///f:/AI/AntiGravity_Projects/Agentic_RAG_System/embeddings/embedding_manager.py)

**Factory pattern** that returns the correct embedding model based on `EMBEDDING_PROVIDER` in config:

- **`local`** → Uses `HuggingFaceEmbeddings` from `langchain-community` wrapping `sentence-transformers/all-MiniLM-L6-v2`
  - 384-dimensional vectors
  - Runs entirely on CPU, no API key
  - First run downloads ~80MB model, cached locally
- **`openai`** → Uses `OpenAIEmbeddings` from `langchain-openai` with `text-embedding-3-small`
  - 1536-dimensional vectors
  - Requires `OPENAI_API_KEY`

The factory returns a LangChain-compatible embedding object that ChromaDB can use directly.

---

### Vector Store Component

#### [NEW] [vectorstore/chroma_store.py](file:///f:/AI/AntiGravity_Projects/Agentic_RAG_System/vectorstore/chroma_store.py)

**Wrapper around ChromaDB** with these methods:

| Method | Description |
|:---|:---|
| `initialize()` | Creates/opens a persistent ChromaDB collection at `CHROMA_PERSIST_DIR` |
| `add_documents(docs, metadatas)` | Splits text using `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", ". ", " ", ""])`, embeds chunks, and adds to collection |
| `query(question, k=5)` | Embeds the question, performs similarity search, returns top-k results with metadata |
| `list_sources()` | Returns unique source URLs currently in the database |
| `get_collection_stats()` | Returns document count, collection name |
| `delete_source(url)` | Removes all chunks from a specific source URL |

**Text splitting strategy:**
- `chunk_size=500` characters — sweet spot for gaming content (descriptions, lore, mechanics)
- `chunk_overlap=50` characters — prevents context-splitting at chunk boundaries
- Separators: `["\n\n", "\n", ". ", " ", ""]` — prioritizes paragraph and sentence boundaries
- Each chunk stores metadata: `{source_url, title, chunk_index, scraped_at}`

---

### LLM Provider Component

#### [NEW] [llm/llm_factory.py](file:///f:/AI/AntiGravity_Projects/Agentic_RAG_System/llm/llm_factory.py)

**Factory function** `get_llm(provider=None)` that returns a LangChain-compatible chat model:

| Provider | Implementation | Connection |
|:---|:---|:---|
| `ollama` | `ChatOpenAI(base_url="http://localhost:11434/v1", api_key="ollama", model=OLLAMA_MODEL)` | Uses Ollama's OpenAI-compatible API — no special SDK needed |
| `openai` | `ChatOpenAI(api_key=OPENAI_API_KEY, model=OPENAI_MODEL)` | Standard OpenAI connection |
| `gemini` | `ChatGoogleGenerativeAI(google_api_key=GOOGLE_API_KEY, model=GEMINI_MODEL)` | Via `langchain-google-genai` |

**Why `ChatOpenAI` for Ollama?** Ollama exposes an OpenAI-compatible API at `localhost:11434/v1`. This means we don't need a separate `langchain-ollama` package — we reuse `langchain-openai` with a different `base_url`. This is the recommended approach.

All returned models support `.bind_tools()` for the LangGraph agent.

---

### Agent Component

#### [NEW] [agents/tools.py](file:///f:/AI/AntiGravity_Projects/Agentic_RAG_System/agents/tools.py)

Three tools decorated with `@tool` for the LangGraph agent:

**1. `vector_search(query: str, num_results: int = 5) -> str`**
- Searches ChromaDB for chunks relevant to the user's query
- Returns formatted results with content snippets and source URLs
- The agent uses this automatically when the user asks a question

**2. `scrape_and_ingest(url: str) -> str`**
- Scrapes the given URL using Crawl4AI
- Chunks and embeds the content
- Stores in ChromaDB
- Returns a summary: "Scraped X words from [URL], created Y chunks"
- The agent can call this when a user says "scrape this URL" or "add this page"

**3. `list_indexed_sources() -> str`**
- Returns a formatted list of all URLs currently in the vector database
- Includes document counts per source
- Useful for the user to see what knowledge the system has

#### [NEW] [agents/rag_agent.py](file:///f:/AI/AntiGravity_Projects/Agentic_RAG_System/agents/rag_agent.py)

**LangGraph ReAct agent** implementation:

```python
# Pseudocode structure (actual implementation will be complete)
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

# 1. Bind tools to LLM
llm_with_tools = get_llm().bind_tools([vector_search, scrape_and_ingest, list_indexed_sources])

# 2. Define agent node
def agent_node(state: MessagesState):
    system_prompt = """You are a gaming knowledge assistant. 
    Use vector_search to find information from the knowledge base.
    Use scrape_and_ingest when asked to add new content.
    Always cite your sources with URLs."""
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    return {"messages": [llm_with_tools.invoke(messages)]}

# 3. Build graph
workflow = StateGraph(MessagesState)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(tools))
workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent")
agent = workflow.compile()
```

**Agent behavior:**
- When user asks a question → agent calls `vector_search` → gets relevant chunks → formulates answer with sources
- When user provides a URL → agent calls `scrape_and_ingest` → confirms ingestion
- When user asks "what do you know?" → agent calls `list_indexed_sources`
- System prompt instructs the agent to always cite sources and admit when it doesn't have information

---

### Streamlit UI

#### [NEW] [app.py](file:///f:/AI/AntiGravity_Projects/Agentic_RAG_System/app.py)

**Chat-based interface** with:

1. **Sidebar** — Configuration panel:
   - LLM provider selector (dropdown: Ollama / OpenAI / Gemini)
   - Model name input field
   - "Scrape URL" input + button (quick-add without typing in chat)
   - Collection stats (number of documents, sources)
   - "Clear chat" button

2. **Main area** — Chat interface:
   - `st.chat_input("Ask about games, or paste a URL to scrape...")` 
   - `st.chat_message("user")` / `st.chat_message("assistant")` for conversation
   - Source attribution in `st.expander("📚 Sources")` under each answer
   - Streaming response display with `st.write_stream`

3. **Session state management**:
   - `st.session_state.messages` — conversation history
   - `st.session_state.agent` — cached LangGraph agent
   - `@st.cache_resource` for embedding model and ChromaDB to avoid reloading

**User flow:**
1. User opens app → sees empty chat with sidebar
2. User pastes a gaming website URL in sidebar → system scrapes and indexes it
3. User asks questions in chat → agent searches vector DB → returns answers with sources
4. User can switch LLM provider mid-session via sidebar

---

### Documentation

#### [NEW] [README.md](file:///f:/AI/AntiGravity_Projects/Agentic_RAG_System/README.md)

Complete setup guide:
1. Prerequisites (Python 3.11+, Ollama optional)
2. Installation steps (venv, pip install, playwright install)
3. Configuration (.env setup)
4. Running the app (`streamlit run app.py`)
5. Usage examples with screenshots placeholders
6. Architecture explanation
7. Troubleshooting common issues

---

## Verification Plan

### Automated Tests

1. **Environment setup verification:**
   ```bash
   python -c "import langchain; import chromadb; import sentence_transformers; print('All imports OK')"
   ```

2. **Embedding test:**
   ```bash
   python -c "from sentence_transformers import SentenceTransformer; m = SentenceTransformer('all-MiniLM-L6-v2'); print(m.encode(['test']).shape)"
   ```
   Expected: `(1, 384)`

3. **ChromaDB test:**
   ```bash
   python -c "import chromadb; c = chromadb.Client(); col = c.create_collection('test'); col.add(ids=['1'], documents=['hello']); print(col.count())"
   ```
   Expected: `1`

4. **Scraper test:**
   ```bash
   python -c "from scraper.web_scraper import scrape_url; import asyncio; result = asyncio.run(scrape_url('https://en.bandainamcoent.eu/elden-ring/elden-ring')); print(f'Scraped {result.word_count} words')"
   ```

5. **End-to-end test:**
   - Scrape the Elden Ring page
   - Query "What is Elden Ring?"
   - Verify the response contains factual information from the scraped page
   - Verify source attribution includes the original URL

### Manual Verification

1. Run `streamlit run app.py` and verify the UI loads
2. Paste `https://en.bandainamcoent.eu/elden-ring/elden-ring` in the sidebar scraper
3. Ask: "What is Elden Ring?" — should return info from the scraped page
4. Ask: "What are the DLCs for Elden Ring?" — should return Shadow of the Erdtree info if scraped
5. Ask: "What sources do you have?" — should list indexed URLs
6. Switch LLM provider in sidebar and verify responses still work

---

## Implementation Order

| Step | Component | Estimated Files |
|:---|:---|:---|
| 1 | Project setup (`.env.example`, `requirements.txt`, `.gitignore`, `config.py`) | 4 files |
| 2 | Embedding manager | 2 files (`__init__.py` + `embedding_manager.py`) |
| 3 | Vector store (ChromaDB wrapper) | 2 files |
| 4 | LLM factory | 2 files |
| 5 | Web scraper | 2 files |
| 6 | Agent tools + ReAct agent | 3 files |
| 7 | Streamlit UI | 1 file |
| 8 | README + verification | 1 file |
| **Total** | | **~17 files** |
