"""
config.py — Centralized configuration for the Agentic RAG System.

Loads all settings from .env (or environment variables) and exposes them
as typed attributes. Validates that required keys exist for the selected
LLM provider so errors are caught at startup, not mid-query.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Force UTF-8 output encoding on Windows to prevent UnicodeEncodeErrors from console emojis
# This affects both our code and Crawl4AI's internal rich logger (which prints → ✅ etc.)
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    # PYTHONUTF8=1 makes the entire process (and subprocesses) use UTF-8
    # Required so Crawl4AI's rich console logger doesn't crash with \u2192 etc.
    os.environ.setdefault("PYTHONUTF8", "1")

# Load .env file from the project root
_env_path = Path(__file__).parent / ".env"
load_dotenv(_env_path)


# =============================================================================
# LLM Configuration
# =============================================================================

LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama").lower()
"""Active LLM provider. One of: 'ollama', 'openai', 'gemini', 'anthropic'."""

VALID_PROVIDERS = {"ollama", "openai", "gemini", "anthropic"}

# Ollama
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5")

# OpenAI
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Google Gemini
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# Anthropic Claude
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")

# Default models per provider (shown in the UI)
PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "ollama": OLLAMA_MODEL,
    "openai": OPENAI_MODEL,
    "gemini": GEMINI_MODEL,
    "anthropic": ANTHROPIC_MODEL,
}

# =============================================================================
# Embedding Configuration
# =============================================================================

EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "local").lower()
"""Embedding model provider. Currently only 'local' is supported (sentence-transformers)."""

LOCAL_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
"""HuggingFace model ID for local embeddings. 384-dimensional, CPU-only."""

# =============================================================================
# ChromaDB Configuration
# =============================================================================

CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
"""Directory where ChromaDB stores its data. Created automatically."""

CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "souls_knowledge")
"""ChromaDB collection name for the souls-like gaming knowledge base."""

# =============================================================================
# Web Scraping Configuration
# =============================================================================

SCRAPE_DELAY_SECONDS: float = float(os.getenv("SCRAPE_DELAY_SECONDS", "2"))
"""Seconds to wait between page requests (politeness delay)."""

MAX_PAGES_PER_DOMAIN: int = int(os.getenv("MAX_PAGES_PER_DOMAIN", "50"))
"""Maximum number of pages to scrape per domain per session."""

RESPECT_ROBOTS_TXT: bool = os.getenv("RESPECT_ROBOTS_TXT", "false").lower() in ("1", "true", "yes")
"""If True, skip URLs that robots.txt disallows. Default: False (fetch everything)."""

# =============================================================================
# Validation Helpers
# =============================================================================

_REQUIRED_KEYS: dict[str, tuple[str, str]] = {
    "openai": ("OPENAI_API_KEY", OPENAI_API_KEY),
    "gemini": ("GOOGLE_API_KEY", GOOGLE_API_KEY),
    "anthropic": ("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY),
}


def validate_provider(provider: str) -> tuple[bool, str]:
    """
    Check that the chosen provider has its API key configured.

    Returns:
        (True, "") if valid, or (False, error_message) if not.
    """
    provider = provider.lower()
    if provider not in VALID_PROVIDERS:
        return False, f"Unknown provider '{provider}'. Choose from: {', '.join(VALID_PROVIDERS)}"

    if provider == "ollama":
        return True, ""  # No API key needed for Ollama

    env_name, value = _REQUIRED_KEYS[provider]
    if not value:
        return False, (
            f"Provider '{provider}' requires {env_name} to be set in your .env file. "
            f"Copy .env.example to .env and add your key."
        )
    return True, ""


def get_model_for_provider(provider: str) -> str:
    """Return the configured model name for a given provider."""
    return PROVIDER_DEFAULT_MODELS.get(provider.lower(), "")
