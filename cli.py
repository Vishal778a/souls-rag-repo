#!/usr/bin/env python
"""
cli.py — Command Line Interface for the Agentic RAG System.

Allows users to:
1. Chat with the LangGraph ReAct agent in real-time with streaming responses.
2. Scrape and index web pages directly from the command line.
3. Query the ChromaDB vector database directly.
4. List, delete, or clear indexed sources.
5. View knowledge base statistics.

Usage:
  python cli.py                       # Start interactive chat REPL
  python cli.py chat "your query"     # Send a single-shot query to the agent
  python cli.py scrape "url"          # Scrape and index a URL
  python cli.py search "query"        # Search the vector store directly
  python cli.py list                  # List all indexed sources
  python cli.py stats                 # Display database stats
  python cli.py delete "url"          # Delete a source URL and its chunks
  python cli.py clear                 # Clear the entire knowledge base
"""

import sys
import os
import argparse
import uuid
from typing import NoReturn

# Ensure UTF-8 output on Windows to support emojis and symbols
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Import project configurations and wrappers
import config
from agents.rag_agent import create_agent
from vectorstore.chroma_store import ChromaStore
from scraper.web_scraper import scrape_url_sync

# Style Helpers (ANSI Escape Codes)
GOLD = "\033[38;5;178m"
RED = "\033[91m"
GREEN = "\033[92m"
CYAN = "\033[96m"
GRAY = "\033[90m"
RESET = "\033[0m"
BOLD = "\033[1m"


def print_banner() -> None:
    """Print the CLI welcome banner with a Souls-like theme."""
    banner = fr"""
{GOLD}========================================================================
   ___  ___  _   _ _     ____    ____    _    ____   ____ _     ___ 
  / __|/ _ \| | | | |   / ___|  |  _ \  / \  / ___| / ___| |   |_ _|
  \__ \ (_) | |_| | |___\___ \  | |_) |/ _ \| |  _  | |   | |    | | 
  |___/\___/ \___/|_____|____/  |  _ </_/ \_\ |_| | | |___| |___ | | 
                                |_| \_\     \____| \____|_____|___|
                       Gaming Knowledge Assistant
========================================================================{RESET}
 {GRAY}Provider: {config.LLM_PROVIDER.upper()} | Model: {config.get_model_for_provider(config.LLM_PROVIDER)}
 Type {GOLD}/help{RESET} for special commands, or simply type your question to chat!
{GOLD}========================================================================{RESET}
"""
    print(banner)


def show_help() -> None:
    """Print help information for interactive mode commands."""
    help_text = f"""
{BOLD}Available commands inside the chat REPL:{RESET}
  {GOLD}/help{RESET} or {GOLD}/h{RESET}          Show this help message.
  {GOLD}/list{RESET} or {GOLD}/l{RESET}          List all indexed game URLs and sources.
  {GOLD}/stats{RESET} or {GOLD}/s{RESET}         Display vector store statistics.
  {GOLD}/scrape <url>{RESET}       Scrape and index a game URL.
  {GOLD}/search <query>{RESET}     Search the vector store directly for similarity.
  {GOLD}/delete <url>{RESET}       Delete a source URL and its chunks from the database.
  {GOLD}/clear{RESET}              Wipe all documents from the database (with confirmation).
  {GOLD}/exit{RESET} or {GOLD}/quit{RESET}      Quit the application.
"""
    print(help_text)


def handle_scrape(url: str, store: ChromaStore) -> None:
    """Scrape and index a URL, logging progress to the console."""
    url = url.strip()
    if not url:
        print(f"{RED}Error: Please specify a valid URL.{RESET}")
        return

    print(f"{GRAY}Scraping page {url}...{RESET}")
    result = scrape_url_sync(url)

    if not result.success:
        print(f"{RED}Scrape Failed: {result.error}{RESET}")
        return

    doc = result.document
    assert doc is not None

    print(f"{GRAY}Indexing chunks into ChromaDB...{RESET}")
    chunks_added = store.add_document(
        content=doc.content,
        url=doc.url,
        title=doc.title,
        scraped_at=doc.scraped_at,
    )

    print(f"\n{GREEN}Success! '{doc.title}' has been indexed.{RESET}")
    print(f"  • URL: {doc.url}")
    print(f"  • Extracted Words: {doc.word_count:,}")
    print(f"  • Chunks Created: {chunks_added}")


def handle_search(query: str, store: ChromaStore) -> None:
    """Run a direct similarity search against the vector database."""
    query = query.strip()
    if not query:
        print(f"{RED}Error: Please provide a search query.{RESET}")
        return

    print(f"{GRAY}Searching vector store for: \"{query}\"...{RESET}")
    results = store.query(query, k=5)

    if not results:
        print(f"{RED}No results found.{RESET}")
        return

    print(f"\n{GOLD}Retrieved {len(results)} relevant chunks:{RESET}\n")
    for idx, r in enumerate(results, 1):
        print(f"{BOLD}[Result {idx}] Relevance: {r.relevance_score:.4f} | Title: {r.title}{RESET}")
        print(f"{GRAY}Source: {r.source_url}{RESET}")
        print(f"--- Content Chunk ---")
        print(r.content.strip())
        print("-" * 50 + "\n")


def handle_list(store: ChromaStore) -> None:
    """List all indexed sources in the vector database."""
    sources = store.list_sources()
    stats = store.get_stats()

    if not sources:
        print(f"\n{GRAY}The vector store is currently empty.{RESET}")
        print(f"Use {GOLD}/scrape <url>{RESET} or run {GOLD}python cli.py scrape \"<url>\"{RESET} to add files.\n")
        return

    print(f"\n{GOLD}Indexed Sources ({stats['total_sources']} total sources, {stats['total_chunks']} chunks):{RESET}")
    for idx, s in enumerate(sources, 1):
        print(f"  {idx}. {BOLD}{s['title']}{RESET}")
        print(f"     URL: {CYAN}{s['url']}{RESET}")
        print(f"     Chunks: {s['chunks']} | Scraped: {s['scraped_at'][:10]}")
    print()


def handle_delete(url: str, store: ChromaStore) -> None:
    """Delete all database entries for a specific source URL."""
    url = url.strip()
    if not url:
        print(f"{RED}Error: Please specify the URL to delete.{RESET}")
        return

    print(f"{GRAY}Deleting all entries for URL: {url}...{RESET}")
    deleted_chunks = store.delete_source(url)

    if deleted_chunks > 0:
        print(f"{GREEN}Successfully deleted source.{RESET} Removed {deleted_chunks} chunks.")
    else:
        print(f"{RED}Source URL not found, or no chunks were deleted.{RESET}")


def handle_clear(store: ChromaStore) -> None:
    """Wipe the database collection, requiring user confirmation."""
    confirm = input(f"{RED}{BOLD}WARNING: This will clear the entire knowledge base. Are you sure? (y/N): {RESET}").strip().lower()
    if confirm in ("y", "yes"):
        print(f"{GRAY}Clearing collection...{RESET}")
        try:
            # Delete all documents by fetching all IDs and deleting them
            collection = store._vector_store._collection
            all_ids = collection.get()["ids"]
            if all_ids:
                collection.delete(ids=all_ids)
                print(f"{GREEN}Collection cleared successfully. Deleted {len(all_ids)} chunks.{RESET}")
            else:
                print(f"{GRAY}Collection is already empty.{RESET}")
        except Exception as e:
            print(f"{RED}Failed to clear collection: {e}{RESET}")
    else:
        print(f"{GRAY}Action cancelled.{RESET}")


def handle_chat_message(user_message: str, agent: any, thread_id: str) -> None:
    """Send a message to the agent and display the streamed response."""
    user_message = user_message.strip()
    if not user_message:
        return

    print(f"\n{GOLD}Agent response:{RESET}")
    print(GRAY + "Thinking..." + RESET, end="", flush=True)

    first_chunk = True
    try:
        for chunk in agent.stream(user_message, thread_id=thread_id):
            if first_chunk:
                # Clear "Thinking..." line
                sys.stdout.write("\r" + " " * 15 + "\r")
                first_chunk = False
            sys.stdout.write(chunk)
            sys.stdout.flush()

        if first_chunk:
            sys.stdout.write("\r" + " " * 15 + "\r")
            # If no streaming content was received, fallback to invoke
            response = agent.invoke(user_message, thread_id=thread_id)
            print(response)
        else:
            print()

        # Display retrieved sources
        sources = agent.get_sources_from_last_response(thread_id=thread_id)
        if sources:
            print(f"\n{GRAY}Sources cited:{RESET}")
            for s in sources:
                print(f" {GRAY}•{RESET} {CYAN}{s}{RESET}")

    except Exception as e:
        sys.stdout.write("\r" + " " * 15 + "\r")
        print(f"{RED}Error communicating with agent: {e}{RESET}")
    print()


def run_repl() -> None:
    """Run the persistent interactive REPL loop."""
    print_banner()
    store = ChromaStore()
    agent = create_agent()
    session_id = f"cli_{uuid.uuid4().hex[:8]}"

    while True:
        try:
            # Styled prompt
            prompt = f"{BOLD}{GOLD}SoulsRAG > {RESET}"
            user_input = input(prompt).strip()

            if not user_input:
                continue

            # Command routing
            if user_input.startswith("/"):
                parts = user_input.split(" ", 1)
                cmd = parts[0].lower()
                arg = parts[1] if len(parts) > 1 else ""

                if cmd in ("/exit", "/quit", "/q"):
                    print(f"\n{GOLD}Farewell, Chosen Undead. May the flames guide thee.{RESET}")
                    break
                elif cmd in ("/help", "/h"):
                    show_help()
                elif cmd in ("/list", "/l"):
                    handle_list(store)
                elif cmd in ("/stats", "/s"):
                    stats = store.get_stats()
                    print(f"\n{GOLD}Vector Store Stats:{RESET}")
                    print(f"  • Collection: {stats['collection_name']}")
                    print(f"  • Storage Dir: {stats['persist_dir']}")
                    print(f"  • Total Chunks: {stats['total_chunks']}")
                    print(f"  • Total Sources: {stats['total_sources']}\n")
                elif cmd == "/scrape":
                    if not arg:
                        print(f"{RED}Error: Usage: /scrape <url>{RESET}")
                    else:
                        handle_scrape(arg, store)
                elif cmd == "/search":
                    if not arg:
                        print(f"{RED}Error: Usage: /search <query>{RESET}")
                    else:
                        handle_search(arg, store)
                elif cmd == "/delete":
                    if not arg:
                        print(f"{RED}Error: Usage: /delete <url>{RESET}")
                    else:
                        handle_delete(arg, store)
                elif cmd == "/clear":
                    handle_clear(store)
                else:
                    print(f"{RED}Unknown command: {cmd}. Type /help for a list of commands.{RESET}")
            else:
                # Ordinary chat message
                handle_chat_message(user_input, agent, session_id)

        except KeyboardInterrupt:
            # Handle Ctrl+C gracefully
            print(f"\n\n{GOLD}Session interrupted. Goodbye!{RESET}")
            break
        except Exception as e:
            print(f"\n{RED}Unexpected error in REPL loop: {e}{RESET}\n")


def main() -> None:
    """Main entry point, parsing subcommands or launching the REPL."""
    parser = argparse.ArgumentParser(
        description="Command Line Interface for the Souls-like Agentic RAG System."
    )
    subparsers = parser.add_subparsers(dest="command", help="Subcommand to run")

    # chat command
    chat_parser = subparsers.add_parser("chat", help="Chat with the agent")
    chat_parser.add_argument("message", nargs="?", help="Optional single question to ask. If omitted, starts REPL.")

    # scrape command
    scrape_parser = subparsers.add_parser("scrape", help="Scrape and index a URL")
    scrape_parser.add_argument("url", help="Web page URL to scrape")

    # search command
    search_parser = subparsers.add_parser("search", help="Directly query vector store")
    search_parser.add_argument("query", help="Keyword or semantic search query")

    # list command
    subparsers.add_parser("list", help="List all indexed sources")

    # stats command
    subparsers.add_parser("stats", help="Display system statistics")

    # delete command
    delete_parser = subparsers.add_parser("delete", help="Delete a source URL")
    delete_parser.add_argument("url", help="URL to remove from database")

    # clear command
    subparsers.add_parser("clear", help="Clear the vector store collection")

    args = parser.parse_args()

    # Route based on parsed arguments
    if args.command is None:
        # Default: enter interactive mode
        run_repl()
    elif args.command == "chat":
        if args.message:
            # Single query mode
            store = ChromaStore()
            if store.count() == 0:
                print(f"{GRAY}Note: Vector database is empty. Direct agent answers might be limited.{RESET}")
            agent = create_agent()
            handle_chat_message(args.message, agent, f"cli_single_{uuid.uuid4().hex[:8]}")
        else:
            run_repl()
    elif args.command == "scrape":
        store = ChromaStore()
        handle_scrape(args.url, store)
    elif args.command == "search":
        store = ChromaStore()
        handle_search(args.query, store)
    elif args.command == "list":
        store = ChromaStore()
        handle_list(store)
    elif args.command == "stats":
        store = ChromaStore()
        stats = store.get_stats()
        print(f"Collection: {stats['collection_name']}")
        print(f"Directory: {stats['persist_dir']}")
        print(f"Total Chunks: {stats['total_chunks']}")
        print(f"Total Sources: {stats['total_sources']}")
    elif args.command == "delete":
        store = ChromaStore()
        handle_delete(args.url, store)
    elif args.command == "clear":
        store = ChromaStore()
        handle_clear(store)


if __name__ == "__main__":
    main()
