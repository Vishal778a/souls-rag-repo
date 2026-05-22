"""
llm/llm_factory.py

LLM provider factory for the Agentic RAG System.

Supports 4 providers:
  - ollama    : Local LLMs via Ollama's OpenAI-compatible API (default: qwen2.5)
  - openai    : OpenAI cloud models (requires OPENAI_API_KEY)
  - gemini    : Google Gemini cloud models (requires GOOGLE_API_KEY)
  - anthropic : Anthropic Claude cloud models (requires ANTHROPIC_API_KEY)

All returned chat models are LangChain-compatible and support .bind_tools()
for use with the LangGraph ReAct agent.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import config

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel


def get_llm(provider: str | None = None, model: str | None = None) -> "BaseChatModel":
    """
    Return a configured LangChain chat model for the given provider.

    Args:
        provider: One of 'ollama', 'openai', 'gemini', 'anthropic'.
                  Defaults to config.LLM_PROVIDER if not specified.
        model:    Model name override. Defaults to the configured model for
                  the provider (e.g., 'qwen2.5' for Ollama).

    Returns:
        A LangChain BaseChatModel instance ready for use with agents.

    Raises:
        ValueError: If provider is unknown or required API key is missing.
        ImportError: If the required provider package is not installed.
    """
    provider = (provider or config.LLM_PROVIDER).lower()
    model = model or config.get_model_for_provider(provider)

    # Validate provider + API key before attempting import
    valid, error = config.validate_provider(provider)
    if not valid:
        raise ValueError(error)

    logger.info("Initializing LLM: provider=%s, model=%s", provider, model)

    if provider == "ollama":
        return _get_ollama_llm(model)
    elif provider == "openai":
        return _get_openai_llm(model)
    elif provider == "gemini":
        return _get_gemini_llm(model)
    elif provider == "anthropic":
        return _get_anthropic_llm(model)
    else:
        raise ValueError(
            f"Unknown provider '{provider}'. "
            f"Valid options: {', '.join(config.VALID_PROVIDERS)}"
        )


def _get_ollama_llm(model: str) -> "BaseChatModel":
    """
    Connect to a locally running Ollama instance via its OpenAI-compatible API.

    Ollama exposes an API at http://localhost:11434/v1 that mimics OpenAI's
    format. We reuse langchain-openai with a custom base_url — no separate
    langchain-ollama package needed.

    Prerequisites:
        - Ollama installed and running: `ollama serve`
        - Model pulled: `ollama pull qwen2.5`
    """
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as e:
        raise ImportError(
            "langchain-openai is required for Ollama. Run: pip install langchain-openai"
        ) from e

    return ChatOpenAI(
        base_url=config.OLLAMA_BASE_URL,
        api_key="ollama",  # Ollama doesn't validate API keys; any string works
        model=model,
        temperature=0.1,  # Low temperature for factual RAG responses
        streaming=True,
    )


def _get_openai_llm(model: str) -> "BaseChatModel":
    """Connect to OpenAI's cloud API. Requires OPENAI_API_KEY in .env."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as e:
        raise ImportError(
            "langchain-openai is required. Run: pip install langchain-openai"
        ) from e

    return ChatOpenAI(
        api_key=config.OPENAI_API_KEY,
        model=model,
        temperature=0.1,
        streaming=True,
    )


def _get_gemini_llm(model: str) -> "BaseChatModel":
    """Connect to Google Gemini's API. Requires GOOGLE_API_KEY in .env."""
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as e:
        raise ImportError(
            "langchain-google-genai is required. "
            "Run: pip install langchain-google-genai"
        ) from e

    return ChatGoogleGenerativeAI(
        google_api_key=config.GOOGLE_API_KEY,
        model=model,
        temperature=0.1,
    )


def _get_anthropic_llm(model: str) -> "BaseChatModel":
    """Connect to Anthropic's Claude API. Requires ANTHROPIC_API_KEY in .env."""
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError as e:
        raise ImportError(
            "langchain-anthropic is required. Run: pip install langchain-anthropic"
        ) from e

    return ChatAnthropic(
        anthropic_api_key=config.ANTHROPIC_API_KEY,
        model_name=model,
        temperature=0.1,
        streaming=True,
    )


def get_available_providers() -> list[dict]:
    """
    Return a list of all providers with their availability status.
    Used by the Streamlit UI to show which providers are configured.
    """
    providers = []
    for name in config.VALID_PROVIDERS:
        valid, error = config.validate_provider(name)
        model = config.get_model_for_provider(name)
        providers.append({
            "name": name,
            "model": model,
            "available": valid,
            "error": error,
        })
    # Sort: available first, then alphabetical
    return sorted(providers, key=lambda p: (not p["available"], p["name"]))
