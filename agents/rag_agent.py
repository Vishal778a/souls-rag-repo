"""
agents/rag_agent.py

LangGraph ReAct agent for the Agentic RAG System.

Architecture:
  - Uses LangGraph's create_react_agent for the reasoning + tool-calling loop
  - System prompt instructs the agent to search knowledge base before answering
  - In-memory conversation history via MemorySaver (per session)
  - Supports all 4 LLM providers transparently

ReAct Loop (Reason → Act → Observe → Repeat):
  1. User query arrives
  2. Agent reasons: "Should I search the knowledge base? Call a tool?"
  3. Agent calls the appropriate tool (vector_search, scrape_and_ingest, etc.)
  4. Tool returns results → agent observes
  5. Agent formulates final answer, always citing source URLs
  6. If insufficient info found, agent says so rather than hallucinating
"""

from __future__ import annotations

import logging
from typing import Iterator

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

logger = logging.getLogger(__name__)

# System prompt injected at the start of every conversation
SYSTEM_PROMPT = """You are a specialized gaming knowledge assistant focused on souls-like games.
Your knowledge base contains information scraped from official game pages and wikis including:
Elden Ring, Dark Souls series, Bloodborne, Sekiro: Shadows Die Twice, Armored Core VI, Lies of P, and similar games.

## Your Behavior Rules:

1. **Always search first**: Before answering ANY gaming question, call vector_search to find relevant information.
   Do not rely on your training data — the knowledge base may have more accurate or current info.

2. **Cite your sources**: Always end your answers with the source URLs from the search results.
   Format: "Sources: [URL1], [URL2]"

3. **Be honest about gaps**: If vector_search returns no relevant results, say so clearly.
   Suggest the user scrape additional pages rather than making up information.

4. **Stay on topic**: You are specialized in souls-like games. For off-topic questions,
   briefly explain your focus and offer to help with game-related queries.

5. **Use scrape_and_ingest when asked**: If a user provides a URL to scrape, use the
   scrape_and_ingest tool immediately. Confirm success with the number of chunks stored.

6. **Use list_indexed_sources when relevant**: If asked "what do you know?" or "what games
   are covered?", use list_indexed_sources to give an accurate answer.

## Answer Style:
- Be concise and specific (not verbose)
- Use bullet points for lists (enemies, items, locations, mechanics)
- Include game-specific terms accurately (Great Runes, Ashes of War, Flask of Wondrous Physick, etc.)
- Do not add disclaimers like "As an AI..." — just answer directly
"""


class RAGAgent:
    """
    Wrapper around a LangGraph ReAct agent for gaming knowledge retrieval.

    This class manages:
    - Agent creation with the configured LLM and tools
    - Conversation memory (per thread_id)
    - Streaming and non-streaming invocation
    - Provider switching at runtime
    """

    def __init__(self, provider: str | None = None, model: str | None = None) -> None:
        """
        Initialize the RAG agent.

        Args:
            provider: LLM provider override (default: from config)
            model:    Model name override (default: from config per provider)
        """
        self._provider = provider
        self._model = model
        self._agent = None
        self._memory = None
        self._build()

    def _build(self) -> None:
        """Build the LangGraph agent with the configured LLM and tools."""
        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.prebuilt import create_react_agent
        from llm.llm_factory import get_llm
        from agents.tools import ALL_TOOLS

        logger.info(
            "Building RAG agent: provider=%s, model=%s",
            self._provider, self._model
        )

        llm = get_llm(provider=self._provider, model=self._model)

        # MemorySaver keeps conversation history in memory for this session
        self._memory = MemorySaver()

        self._agent = create_react_agent(
            model=llm,
            tools=ALL_TOOLS,
            checkpointer=self._memory,
            # Prepend system prompt to every invocation
            prompt=SystemMessage(content=SYSTEM_PROMPT),
        )

        logger.info("RAG agent built successfully.")

    def invoke(self, user_message: str, thread_id: str = "default") -> str:
        """
        Send a message to the agent and get a complete response.

        Args:
            user_message: The user's query.
            thread_id:    Conversation ID for memory isolation (one per Streamlit session).

        Returns:
            The agent's final text response.
        """
        config = {"configurable": {"thread_id": thread_id}}
        input_state = {"messages": [HumanMessage(content=user_message)]}

        response = self._agent.invoke(input_state, config=config)

        # Extract the last AI message content
        messages = response.get("messages", [])
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                return str(msg.content)
        return "I was unable to generate a response. Please try again."

    def stream(self, user_message: str, thread_id: str = "default") -> Iterator[str]:
        """
        Stream the agent's response token by token.

        Args:
            user_message: The user's query.
            thread_id:    Conversation ID for memory isolation.

        Yields:
            Text chunks as they are generated by the LLM.
        """
        config_dict = {"configurable": {"thread_id": thread_id}}
        input_state = {"messages": [HumanMessage(content=user_message)]}

        # stream_mode="messages" yields individual message chunks
        for chunk, metadata in self._agent.stream(
            input_state,
            config=config_dict,
            stream_mode="messages",
        ):
            if isinstance(chunk, AIMessage) and chunk.content:
                # Only yield content from the final answer, not tool calls
                if not chunk.tool_calls and not getattr(chunk, 'additional_kwargs', {}).get('tool_calls'):
                    yield str(chunk.content)

    def get_sources_from_last_response(self, thread_id: str = "default") -> list[str]:
        """
        Extract source URLs mentioned in the last agent response for the UI.
        Returns a list of URLs found in the most recent assistant message.
        """
        try:
            config_dict = {"configurable": {"thread_id": thread_id}}
            state = self._agent.get_state(config_dict)
            messages = state.values.get("messages", [])

            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.content:
                    content = str(msg.content)
                    import re
                    urls = re.findall(r'https?://[^\s\)\]\,\"\']+', content)
                    return list(dict.fromkeys(urls))  # deduplicate preserving order
        except Exception:
            pass
        return []

    def rebuild(self, provider: str, model: str) -> None:
        """
        Rebuild the agent with a new LLM provider/model.
        Called when the user switches providers in the Streamlit UI.
        """
        logger.info("Rebuilding agent: provider=%s, model=%s", provider, model)
        self._provider = provider
        self._model = model
        self._build()


def create_agent(provider: str | None = None, model: str | None = None) -> RAGAgent:
    """
    Factory function to create a RAGAgent instance.

    Args:
        provider: LLM provider (default from config).
        model:    Model name (default from config per provider).

    Returns:
        Configured RAGAgent instance.
    """
    return RAGAgent(provider=provider, model=model)
