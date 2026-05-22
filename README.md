# ⚔️ Agentic RAG System — Souls-like Gaming Knowledge Base

A locally-running, agentic RAG (Retrieval-Augmented Generation) system that scrapes souls-like gaming websites, stores content in a vector database, and answers your questions using any LLM.

**Supports:** Elden Ring, Dark Souls series, Bloodborne, Sekiro, Armored Core VI, Lies of P, and more.

---

## 🧠 Architecture

```
User Query
    │
    ▼
Streamlit Chat UI (app.py)
    │
    ▼
LangGraph ReAct Agent (agents/rag_agent.py)
    │ ┌─────────────────┬───────────────────┬──────────────────┐
    ▼ ▼                 ▼                   ▼                  ▼
vector_search    scrape_and_ingest   list_indexed_sources
    │                   │
    ▼                   ▼
ChromaDB           Crawl4AI
(vectorstore/)     (scraper/)
    │
    ▼
sentence-transformers
(all-MiniLM-L6-v2)
    │
    ▼
LLM Response
(Ollama / OpenAI / Gemini / Anthropic)
```

---

## 🚀 Setup

### Prerequisites

- **Python 3.11 or 3.12** (not 3.13)
- **Ollama installed** (for local LLM) — download from [ollama.com](https://ollama.com/)
- At least one LLM configured (Ollama with qwen2.5 is the default, no API key needed)

### 1. Pull the Ollama Model

```powershell
ollama pull qwen2.5
```

Verify it works:
```powershell
ollama run qwen2.5 "Hello, what is Elden Ring?"
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Set Up Crawl4AI (installs Playwright browsers)

```powershell
crawl4ai-setup
crawl4ai-doctor    # Verify setup
```

### 5. Configure Environment Variables

```powershell
copy .env.example .env
```

Edit `.env` and fill in the providers you want to use:

```env
# Default: Ollama (no API key needed)
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5

# Optional: Cloud providers
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=AIza...
ANTHROPIC_API_KEY=sk-ant-...
```

### 6. Run the Streamlit App

```powershell
streamlit run app.py
```

Open your browser at: **http://localhost:8501**

### 7. Run the CLI App (Alternative Terminal Interface)

```powershell
python cli.py
```

---

## 🎮 Usage

### Scraping Game Pages

**Option A: Sidebar Presets**
Click the ⬇️ button next to any game in the sidebar to automatically scrape its wiki and official page.

**Option B: Custom URL**
Paste any URL in the "Add a Web Page" field and click "Scrape & Index".

**Option C: Chat**
Type in the chat: `"Please scrape https://eldenring.wiki.fextralife.com/Elden+Ring+Wiki"`

### Asking Questions

Once pages are scraped, ask anything:
- `"What is the Elden Ring?"`
- `"How do I defeat Malenia, Blade of Miquella?"`
- `"What are Great Runes in Elden Ring?"`
- `"Compare the difficulty of Dark Souls 1 vs Elden Ring"`
- `"What is the lore behind the Erdtree?"`

### Switching LLM Providers

Use the **Provider dropdown** in the sidebar to switch between:
- 🖥️ **Ollama** — Local, free, private (requires Ollama running)
- 🟢 **OpenAI** — GPT-4o-mini (requires API key)
- 💎 **Google Gemini** — gemini-2.0-flash (requires API key)
- 🔵 **Anthropic** — Claude Sonnet (requires API key)

No restart needed — switches mid-session.

### 💻 Command Line Interface (CLI)

You can run the entire RAG system directly in your terminal using `cli.py`.

#### A. Interactive Chat REPL
Launch the persistent REPL to chat with the agent and run inline slash commands:
```powershell
python cli.py
```
Inside the REPL, type your questions directly or use special commands:
* `/help` or `/h` — Show available commands
* `/list` or `/l` — List all indexed sources
* `/stats` or `/s` — Show vector database statistics
* `/scrape <url>` — Scrape and index a web page
* `/search <query>` — Run a direct similarity search in the vector DB
* `/delete <url>` — Delete a source URL and its chunks
* `/clear` — Clear the entire collection (requires confirmation)
* `/exit` or `/quit` — Exit the REPL

#### B. Single-Shot Terminal Commands
Run commands in single-shot mode without launching the persistent REPL:
```powershell
# Send a question to the agent (with real-time streaming response)
python cli.py chat "How do I beat Margit?"

# Scrape and index a game URL
python cli.py scrape "https://eldenring.wiki.gg/wiki/ELDEN_RING"

# Directly search the vector store
python cli.py search "Elden Ring release date"

# List indexed sources and display stats
python cli.py list
python cli.py stats

# Delete a source URL or clear the DB
python cli.py delete "https://quotes.toscrape.com/"
python cli.py clear
```

---

## 📁 Project Structure

```
Agentic_RAG_System/
├── app.py                    # Streamlit UI
├── config.py                 # Centralized config (reads .env)
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
│
├── agents/
│   ├── tools.py              # 3 agent tools (search, scrape, list)
│   └── rag_agent.py          # LangGraph ReAct agent
│
├── scraper/
│   └── web_scraper.py        # Crawl4AI async scraper
│
├── vectorstore/
│   └── chroma_store.py       # ChromaDB wrapper
│
├── embeddings/
│   └── embedding_manager.py  # Local embedding model
│
├── llm/
│   └── llm_factory.py        # LLM provider factory
│
└── data/
    └── souls_urls.json       # Pre-seeded game URLs
```

---

## 🔧 Troubleshooting

### "Ollama connection refused"
Make sure Ollama is running:
```powershell
ollama serve
```

### "Model not found"
Pull the model first:
```powershell
ollama pull qwen2.5
```

### "crawl4ai not found" or Playwright errors
```powershell
pip install crawl4ai
crawl4ai-setup
```

### Slow embedding on first run
The `all-MiniLM-L6-v2` model (~80MB) is downloaded from HuggingFace on first use.
Subsequent runs load from the local cache at `~/.cache/huggingface/`.

### ChromaDB issues
If the database gets corrupted, delete and recreate it:
```powershell
Remove-Item -Recurse -Force .\chroma_db\
```
Then re-scrape your sources.

### Import errors
Make sure you're using Python 3.11 or 3.12 (not 3.13):
```powershell
python --version
```

---

## 🧪 Verification Tests

Run these to verify everything is working:

```powershell
# 1. Test imports
python -c "import langchain; import chromadb; import sentence_transformers; print('✅ All imports OK')"

# 2. Test embedding model
python -c "from sentence_transformers import SentenceTransformer; m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); print('✅ Embeddings:', m.encode(['test']).shape)"

# 3. Test ChromaDB
python -c "import chromadb; c = chromadb.Client(); col = c.create_collection('test'); col.add(ids=['1'], documents=['hello world']); print('✅ ChromaDB count:', col.count())"

# 4. Test Ollama
python -c "from openai import OpenAI; c = OpenAI(base_url='http://localhost:11434/v1', api_key='ollama'); r = c.chat.completions.create(model='qwen2.5', messages=[{'role':'user','content':'Say OK'}]); print('✅ Ollama:', r.choices[0].message.content)"
```

---

## 📦 Key Dependencies

| Package | Purpose |
|:---|:---|
| `langchain` + `langgraph` | Agent framework + ReAct loop |
| `langchain-openai` | Ollama (OpenAI-compatible) + OpenAI |
| `langchain-google-genai` | Google Gemini |
| `langchain-anthropic` | Anthropic Claude |
| `chromadb` + `langchain-chroma` | Vector database |
| `sentence-transformers` | Local embeddings (all-MiniLM-L6-v2) |
| `crawl4ai` | Web scraping with Playwright |
| `streamlit` | Chat UI |

---

*"Rise, Tarnished, and let thine knowledge guide thee."*
