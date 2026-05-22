"""
app.py — Streamlit Chat UI for the Agentic RAG System

A souls-like gaming knowledge assistant powered by:
  - Crawl4AI web scraping (gaming websites → vector DB)
  - ChromaDB local vector storage
  - LangGraph ReAct agent (reason → search → answer)
  - Any LLM: Ollama (local), OpenAI, Google Gemini, Anthropic Claude

Run: streamlit run app.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------------------
# Logging setup (before any imports that use loggers)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page Config — must be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Souls RAG Assistant",
    page_icon="⚔️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — Dark souls-like aesthetic
# ---------------------------------------------------------------------------
st.markdown("""
<style>
  /* Dark background */
  .stApp {
    background-color: #0d0d0d;
    color: #c9b88a;
  }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background-color: #111111;
    border-right: 1px solid #2a2a2a;
  }

  /* Chat messages */
  [data-testid="stChatMessage"] {
    background-color: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-radius: 8px;
    margin-bottom: 8px;
  }

  /* Buttons */
  .stButton button {
    background-color: #1e1200;
    color: #c9b88a;
    border: 1px solid #5a4a2a;
    border-radius: 4px;
    transition: all 0.2s;
  }
  .stButton button:hover {
    background-color: #2e1f00;
    border-color: #c9b88a;
    color: #fff8e7;
  }

  /* Selectbox, text input */
  .stSelectbox > div, .stTextInput > div > div {
    background-color: #1a1a1a !important;
    border-color: #3a3a3a !important;
    color: #c9b88a !important;
  }

  /* Success / error / info boxes */
  .stSuccess { background-color: #0d2010; border-color: #1a5a2a; }
  .stError   { background-color: #200d0d; border-color: #5a1a1a; }
  .stInfo    { background-color: #0d1520; border-color: #1a3a5a; }

  /* Expander */
  .streamlit-expanderHeader {
    background-color: #1a1a1a;
    color: #8a7a5a;
    border: 1px solid #2a2a2a;
  }

  /* Title styling */
  h1, h2, h3 { color: #c9b88a !important; }

  /* Metric boxes */
  [data-testid="stMetric"] {
    background-color: #1a1a1a;
    padding: 8px;
    border-radius: 6px;
    border: 1px solid #2a2a2a;
  }

  /* Divider */
  hr { border-color: #3a3a3a; }

  /* Chat input */
  [data-testid="stChatInput"] textarea {
    background-color: #1a1a1a !important;
    color: #c9b88a !important;
    border-color: #3a3a3a !important;
  }

  /* Progress bar */
  .stProgress > div > div { background-color: #c9b88a; }

  /* Spinner */
  .stSpinner { color: #c9b88a; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Resource Loaders
# @st.cache_resource prevents reloading on every Streamlit rerun
# ---------------------------------------------------------------------------

@st.cache_resource
def load_vector_store():
    """Load ChromaDB once and share across all sessions."""
    from vectorstore.chroma_store import ChromaStore
    return ChromaStore()


@st.cache_resource
def setup_playwright() -> bool:
    """
    Install the Playwright Chromium browser if it isn't already present.
    Cached so this only runs once per Streamlit server lifecycle.
    This is required on Streamlit Community Cloud where browsers aren't
    pre-installed — Crawl4AI needs Playwright's Chromium to scrape pages.
    """
    import subprocess
    try:
        result = subprocess.run(
            [sys.executable, "-m", "playwright", "install", "chromium"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode == 0:
            logger.info("Playwright Chromium installed/verified successfully.")
            return True
        else:
            logger.warning("playwright install exited with code %d: %s", result.returncode, result.stderr[:500])
            return False
    except Exception as e:
        logger.warning("Could not install Playwright browser: %s", e)
        return False


@st.cache_resource
def load_souls_urls() -> dict:
    """Load pre-seeded souls-like game URLs from data/souls_urls.json."""
    urls_path = Path(__file__).parent / "data" / "souls_urls.json"
    if urls_path.exists():
        with open(urls_path, "r") as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------

def init_session_state():
    """Initialize all session state variables on first load."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]

    if "agent" not in st.session_state:
        st.session_state.agent = None

    if "current_provider" not in st.session_state:
        import config
        st.session_state.current_provider = config.LLM_PROVIDER

    if "current_model" not in st.session_state:
        import config
        st.session_state.current_model = config.get_model_for_provider(config.LLM_PROVIDER)

    if "agent_error" not in st.session_state:
        st.session_state.agent_error = ""


def get_or_create_agent(provider: str, model: str):
    """
    Get the existing agent or create a new one if provider/model changed.
    """
    needs_rebuild = (
        st.session_state.agent is None
        or st.session_state.current_provider != provider
        or st.session_state.current_model != model
    )

    if needs_rebuild:
        try:
            from agents.rag_agent import create_agent
            with st.spinner(f"⚙️ Connecting to {provider} ({model})..."):
                st.session_state.agent = create_agent(provider=provider, model=model)
            st.session_state.current_provider = provider
            st.session_state.current_model = model
            st.session_state.agent_error = ""
        except Exception as e:
            st.session_state.agent_error = str(e)
            st.session_state.agent = None
            return None

    return st.session_state.agent


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar():
    """Render the full sidebar with LLM config, scraping tools, and stats."""
    import config as cfg
    store = load_vector_store()
    souls_urls = load_souls_urls()

    with st.sidebar:
        # Header
        st.markdown("## ⚔️ Souls RAG Assistant")
        st.markdown("*Knowledge of the Lands Between and beyond*")
        st.divider()

        # ------------------------------------------------------------------
        # LLM Configuration
        # ------------------------------------------------------------------
        st.markdown("### 🧠 LLM Provider")

        provider_options = ["ollama", "openai", "gemini", "anthropic"]
        provider_icons = {
            "ollama": "🖥️ Ollama (Local)",
            "openai": "🟢 OpenAI",
            "gemini": "💎 Google Gemini",
            "anthropic": "🔵 Anthropic Claude",
        }

        selected_provider = st.selectbox(
            "Provider",
            options=provider_options,
            format_func=lambda x: provider_icons.get(x, x),
            index=provider_options.index(st.session_state.current_provider)
                  if st.session_state.current_provider in provider_options else 0,
            label_visibility="collapsed",
        )

        # Default models per provider
        default_models = {
            "ollama": cfg.OLLAMA_MODEL,
            "openai": cfg.OPENAI_MODEL,
            "gemini": cfg.GEMINI_MODEL,
            "anthropic": cfg.ANTHROPIC_MODEL,
        }

        # If provider changed, reset model to default
        if selected_provider != st.session_state.current_provider:
            st.session_state.current_model = default_models[selected_provider]

        selected_model = st.text_input(
            "Model name",
            value=st.session_state.current_model,
            placeholder=f"e.g. {default_models[selected_provider]}",
        )

        # Validate provider config
        valid, error_msg = cfg.validate_provider(selected_provider)
        if not valid:
            st.error(f"⚠️ {error_msg}")
        else:
            st.success(f"✅ Ready: {selected_provider}/{selected_model}")

        if st.session_state.agent_error:
            st.error(f"Agent error: {st.session_state.agent_error}")

        st.divider()

        # ------------------------------------------------------------------
        # Knowledge Base Stats
        # ------------------------------------------------------------------
        st.markdown("### 📚 Knowledge Base")
        stats = store.get_stats()
        col1, col2 = st.columns(2)
        col1.metric("Chunks", f"{stats['total_chunks']:,}")
        col2.metric("Sources", stats["total_sources"])

        st.divider()

        # ------------------------------------------------------------------
        # Scrape a Custom URL
        # ------------------------------------------------------------------
        st.markdown("### 🌐 Add a Web Page")
        custom_url = st.text_input(
            "URL to scrape",
            placeholder="https://...",
            key="custom_url_input",
            label_visibility="collapsed",
        )
        if st.button("🔍 Scrape & Index", use_container_width=True, disabled=not custom_url):
            _scrape_and_index_url(custom_url, store)

        st.divider()

        # ------------------------------------------------------------------
        # Souls-like Game Presets
        # ------------------------------------------------------------------
        st.markdown("### 🎮 Souls-like Presets")
        st.caption("One-click scraping for popular games")

        for game_name, urls in souls_urls.items():
            col_game, col_btn = st.columns([3, 1])
            col_game.markdown(f"**{game_name}**")
            if col_btn.button("⬇️", key=f"scrape_{game_name}", help=f"Scrape {game_name} pages"):
                for url in urls:
                    _scrape_and_index_url(url, store)

        st.divider()

        # ------------------------------------------------------------------
        # Source List
        # ------------------------------------------------------------------
        with st.expander("📋 Indexed Sources", expanded=False):
            sources = store.list_sources()
            if not sources:
                st.info("No sources indexed yet.")
            else:
                for src in sources:
                    st.markdown(
                        f"**{src['title']}**  \n"
                        f"🔗 `{src['url'][:50]}...`  \n"
                        f"📦 {src['chunks']} chunks"
                    )
                    st.divider()

        # ------------------------------------------------------------------
        # Chat Controls
        # ------------------------------------------------------------------
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.session_id = str(uuid.uuid4())[:8]
            st.rerun()

    return selected_provider, selected_model


def _scrape_and_index_url(url: str, store) -> None:
    """Scrape a URL and add it to the vector store, with Streamlit status feedback."""
    from scraper.web_scraper import scrape_url_sync

    with st.spinner(f"🕷️ Scraping {url[:50]}..."):
        result = scrape_url_sync(url)

    if result.success:
        doc = result.document
        with st.spinner(f"💾 Indexing '{doc.title}'..."):
            chunks = store.add_document(
                content=doc.content,
                url=doc.url,
                title=doc.title,
                scraped_at=doc.scraped_at,
            )
        st.sidebar.success(
            f"✅ Indexed **{doc.title}**\n"
            f"{doc.word_count:,} words → {chunks} chunks"
        )
        st.cache_resource.clear()  # Refresh cached store reference
    else:
        st.sidebar.error(f"❌ Failed: {result.error[:100]}")


# ---------------------------------------------------------------------------
# Main Chat Interface
# ---------------------------------------------------------------------------

def render_chat(provider: str, model: str):
    """Render the main chat area."""

    # Header
    st.markdown(
        """
        <div style="text-align: center; padding: 20px 0 10px 0;">
            <h1 style="font-size: 2.5rem; letter-spacing: 0.1em;">⚔️ SOULS RAG ASSISTANT</h1>
            <p style="color: #8a7a5a; font-style: italic; margin-top: -10px;">
                The knowledge of the Lands Between, bound in a vector database
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Welcome message (shown only when chat is empty)
    if not st.session_state.messages:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #1a1200, #0d0a00);
            border: 1px solid #3a2a00;
            border-radius: 10px;
            padding: 24px;
            margin: 20px 0;
            text-align: center;
        ">
            <h3 style="color: #c9b88a;">Welcome, Tarnished</h3>
            <p style="color: #8a7a5a;">
                Ask me anything about souls-like games — bosses, lore, mechanics, items, builds.
                <br>Use the sidebar to scrape game pages and expand my knowledge.
            </p>
            <div style="margin-top: 16px; color: #5a4a2a; font-size: 0.85rem;">
                Try asking: <em>"What is the Elden Ring?", "How do I beat Malenia?", "What are Great Runes?"</em>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "⚔️"):
            st.markdown(msg["content"])
            # Show sources in expander if available
            if msg.get("sources"):
                with st.expander("📚 Sources", expanded=False):
                    for src in msg["sources"]:
                        st.markdown(f"🔗 [{src}]({src})")

    # Chat input
    user_input = st.chat_input(
        "Ask about souls-like games, or paste a URL to scrape...",
        key="chat_input",
    )

    if user_input:
        # Append user message to history
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(user_input)

        # Get or create agent
        agent = get_or_create_agent(provider, model)

        if agent is None:
            with st.chat_message("assistant", avatar="⚔️"):
                st.error(
                    f"Cannot connect to **{provider}** ({model}). "
                    f"Error: {st.session_state.agent_error}"
                )
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"❌ Error: {st.session_state.agent_error}",
            })
            return

        # Stream the response
        with st.chat_message("assistant", avatar="⚔️"):
            response_container = st.empty()
            full_response = ""

            try:
                with st.spinner("🗡️ Searching the knowledge base..."):
                    # Use streaming for a ChatGPT-like experience
                    for chunk in agent.stream(
                        user_input,
                        thread_id=st.session_state.session_id
                    ):
                        full_response += chunk
                        response_container.markdown(full_response + "▌")

                response_container.markdown(full_response)

                # Extract sources mentioned in the response
                sources = agent.get_sources_from_last_response(
                    thread_id=st.session_state.session_id
                )

                if sources:
                    with st.expander("📚 Sources", expanded=True):
                        for src in sources:
                            st.markdown(f"🔗 [{src}]({src})")

            except Exception as e:
                error_msg = str(e)
                logger.exception("Agent invocation failed")
                full_response = f"❌ Error: {error_msg}"
                response_container.error(full_response)
                sources = []

        # Append assistant response to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": sources if 'sources' in locals() else [],
        })


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main():
    import config as cfg

    init_session_state()

    # Install/verify Playwright Chromium browser (cached — runs once per server start)
    # Required on Streamlit Community Cloud where browsers aren't pre-installed
    setup_playwright()

    # Show a banner on cloud if Ollama is selected (Ollama is local-only)
    if cfg.is_cloud_environment() and cfg.LLM_PROVIDER == "ollama":
        st.warning(
            "⚠️ **Ollama is not available on Streamlit Community Cloud** — it's a local LLM server. "
            "Please select **OpenAI**, **Google Gemini**, or **Anthropic** from the sidebar "
            "and add your API key in the Streamlit Secrets manager.",
            icon="🖥️",
        )

    # Render sidebar (returns selected provider + model)
    provider, model = render_sidebar()

    # Render main chat
    render_chat(provider, model)


if __name__ == "__main__":
    main()
