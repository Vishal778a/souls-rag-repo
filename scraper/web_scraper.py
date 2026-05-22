"""
scraper/web_scraper.py

Async web scraper for the Agentic RAG System.

Uses Crawl4AI (Playwright-based) to scrape JavaScript-rendered gaming websites
and convert them to clean Markdown text suitable for RAG ingestion.

Key Features:
  - Handles dynamically rendered pages (React/Vue gaming sites) via Playwright
  - Automatically strips navigation, ads, footers — returns clean content
  - Async architecture for non-blocking operation in the agent
  - Configurable delay between requests (robots.txt politeness)
  - Deduplication: tracks already-scraped URLs in this session
  - Returns structured ScrapedDocument objects with metadata

Prerequisites:
  pip install crawl4ai
  crawl4ai-setup   (installs Playwright browsers)
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Model
# ---------------------------------------------------------------------------

@dataclass
class ScrapedDocument:
    """Represents a successfully scraped web page, ready for RAG ingestion."""
    url: str
    title: str
    content: str          # Clean Markdown text (boilerplate stripped)
    scraped_at: str       # ISO 8601 UTC timestamp
    word_count: int
    char_count: int


@dataclass
class ScrapeResult:
    """Result of a scrape operation, which may succeed or fail."""
    url: str
    success: bool
    document: ScrapedDocument | None = None
    error: str = ""


# ---------------------------------------------------------------------------
# Robots.txt Checker
# ---------------------------------------------------------------------------

def _is_allowed_by_robots(url: str) -> bool:
    """
    Check if scraping the given URL is allowed by robots.txt.

    Returns True if allowed (or if robots.txt cannot be fetched).
    We use a permissive fallback: if we can't read robots.txt, we proceed.
    """
    try:
        parsed = urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        rp = RobotFileParser()
        rp.set_url(robots_url)
        rp.read()
        allowed = rp.can_fetch("*", url)
        if not allowed:
            logger.warning("robots.txt disallows scraping: %s", url)
        return allowed
    except Exception as e:
        logger.debug("Could not read robots.txt (proceeding anyway): %s", e)
        return True  # Permissive fallback


# ---------------------------------------------------------------------------
# Core Scrape Function
# ---------------------------------------------------------------------------

async def scrape_url(url: str, ignore_robots: bool | None = None) -> ScrapeResult:
    """
    Scrape a single URL and return its cleaned content as a ScrapedDocument.

    Uses Crawl4AI's AsyncWebCrawler which:
      - Launches a headless Chromium browser via Playwright
      - Waits for dynamic JavaScript content to fully render
      - Extracts the main content and converts it to clean Markdown
      - Automatically filters out navigation, ads, footers, sidebars

    Args:
        url:           The full URL to scrape (must start with http:// or https://)
        ignore_robots: If True, bypass robots.txt even if RESPECT_ROBOTS_TXT=true.
                       If None (default), follows the RESPECT_ROBOTS_TXT config value.

    Returns:
        ScrapeResult with success=True and a ScrapedDocument on success,
        or success=False and an error message on failure.
    """
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        return ScrapeResult(url=url, success=False, error="URL must start with http:// or https://")

    # Determine whether to enforce robots.txt for this call
    # ignore_robots=True  → always skip robots check
    # ignore_robots=False → always enforce robots check
    # ignore_robots=None  → use RESPECT_ROBOTS_TXT from config (default: False = skip check)
    should_check_robots = config.RESPECT_ROBOTS_TXT if ignore_robots is None else (not ignore_robots)

    if should_check_robots and not _is_allowed_by_robots(url):
        return ScrapeResult(
            url=url,
            success=False,
            error=(
                f"Scraping disallowed by robots.txt for {url}. "
                "To override, set RESPECT_ROBOTS_TXT=false in your .env file "
                "or pass ignore_robots=True when calling scrape_url()."
            ),
        )

    try:
        from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
        from crawl4ai.async_logger import AsyncLogger
    except ImportError:
        return ScrapeResult(
            url=url,
            success=False,
            error=(
                "crawl4ai is not installed. "
                "Run: pip install crawl4ai && crawl4ai-setup"
            ),
        )

    logger.info("Scraping URL: %s", url)

    try:
        # Determine extra browser arguments based on environment:
        # Avoid --single-process as it is extremely unstable and causes Chromium to crash unexpectedly.
        extra_args = []
        if config.is_cloud_environment():
            extra_args = [
                "--no-sandbox",
                "--disable-dev-shm-usage",   # Use /tmp instead of /dev/shm (limited in containers)
                "--disable-gpu",
            ]

        browser_cfg = BrowserConfig(
            headless=True,
            verbose=False,
            extra_args=extra_args,
        )

        # CrawlerRunConfig: domcontentloaded is more reliable than networkidle
        run_cfg = CrawlerRunConfig(
            word_count_threshold=10,        # Ignore tiny text fragments
            wait_until="domcontentloaded",  # More reliable than networkidle
            page_timeout=30000,             # 30 second timeout per page
            remove_overlay_elements=True,   # Remove cookie banners, popups
            exclude_external_links=True,
        )

        # Use a silent logger so Crawl4AI never prints Unicode arrows/emojis
        # to the Windows console (which crashes on cp1252 encoding)
        try:
            from crawl4ai.async_logger import AsyncLogger, LogLevel
            silent_logger = AsyncLogger(log_level=LogLevel.CRITICAL, verbose=False)
        except Exception:
            silent_logger = None

        crawler_kwargs = {"config": browser_cfg}
        if silent_logger is not None:
            crawler_kwargs["logger"] = silent_logger

        async with AsyncWebCrawler(**crawler_kwargs) as crawler:
            result = await crawler.arun(url=url, config=run_cfg)

        if not result.success:
            error_msg = getattr(result, "error_message", "Unknown crawl error")
            logger.error("Crawl4AI failed for %s: %s", url, error_msg)
            return ScrapeResult(url=url, success=False, error=error_msg)

        # Extract content
        content = result.markdown or result.cleaned_html or ""
        title = result.metadata.get("title", "") if result.metadata else ""
        if not title:
            title = urlparse(url).path.strip("/").replace("-", " ").title() or url

        # Clean up the content
        content = _clean_content(content)

        if not content or len(content.strip()) < 100:
            return ScrapeResult(
                url=url,
                success=False,
                error=f"Insufficient content extracted from {url} (got {len(content)} chars). "
                      "The page may be heavily JavaScript-protected.",
            )

        word_count = len(content.split())
        scraped_at = datetime.now(timezone.utc).isoformat()

        doc = ScrapedDocument(
            url=url,
            title=title,
            content=content,
            scraped_at=scraped_at,
            word_count=word_count,
            char_count=len(content),
        )

        logger.info(
            "Successfully scraped '%s': %d words, %d chars.",
            title, word_count, len(content)
        )
        return ScrapeResult(url=url, success=True, document=doc)

    except asyncio.TimeoutError:
        return ScrapeResult(url=url, success=False, error=f"Timeout scraping {url}")
    except Exception as e:
        logger.exception("Unexpected error scraping %s", url)
        return ScrapeResult(url=url, success=False, error=str(e))


def _clean_content(text: str) -> str:
    """
    Post-process extracted markdown to remove common boilerplate patterns
    that Crawl4AI may not fully strip (e.g., cookie notices, repetitive nav text).
    """
    if not text:
        return ""

    lines = text.splitlines()
    cleaned = []
    seen_lines: set[str] = set()

    for line in lines:
        stripped = line.strip()
        # Skip blank lines only if there are 2+ consecutive blanks
        if not stripped:
            if cleaned and cleaned[-1] != "":
                cleaned.append("")
            continue
        # Deduplicate identical lines (catches repeated nav items)
        if stripped in seen_lines and len(stripped) < 80:
            continue
        seen_lines.add(stripped)
        cleaned.append(line)

    return "\n".join(cleaned).strip()


# ---------------------------------------------------------------------------
# Batch Scraper (for multiple URLs)
# ---------------------------------------------------------------------------

async def scrape_urls_batch(
    urls: list[str],
    delay: float | None = None,
    on_progress: callable | None = None,
    ignore_robots: bool | None = None,
) -> list[ScrapeResult]:
    """
    Scrape multiple URLs sequentially with a politeness delay between requests.

    Args:
        urls:          List of URLs to scrape.
        delay:         Seconds to wait between requests. Defaults to config value.
        on_progress:   Optional callback(current_index, total, url) for progress updates.
        ignore_robots: If True, bypass robots.txt for all URLs in the batch.
                       If None, uses the RESPECT_ROBOTS_TXT .env setting.

    Returns:
        List of ScrapeResult objects (one per URL, in order).
    """
    delay = delay if delay is not None else config.SCRAPE_DELAY_SECONDS
    results = []

    for i, url in enumerate(urls):
        if on_progress:
            on_progress(i, len(urls), url)

        result = await scrape_url(url, ignore_robots=ignore_robots)
        results.append(result)

        # Politeness delay between requests (skip after the last one)
        if i < len(urls) - 1 and delay > 0:
            logger.debug("Waiting %.1fs before next request...", delay)
            await asyncio.sleep(delay)

    return results


# ---------------------------------------------------------------------------
# Synchronous Wrapper (for use in non-async contexts like Streamlit threads)
# ---------------------------------------------------------------------------

def scrape_url_sync(url: str, ignore_robots: bool | None = None) -> ScrapeResult:
    """
    Synchronous wrapper around scrape_url() for use in Streamlit callbacks.

    Streamlit runs in a thread that may or may not have an event loop.
    This function handles both cases safely.

    Args:
        url:           The URL to scrape.
        ignore_robots: Pass True to bypass robots.txt, False to enforce it,
                       or None to follow the RESPECT_ROBOTS_TXT .env setting.
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # We're inside an existing event loop (e.g., Jupyter, some Streamlit setups)
            # Use a new thread with its own event loop
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(asyncio.run, scrape_url(url, ignore_robots=ignore_robots))
                return future.result(timeout=60)
        else:
            return loop.run_until_complete(scrape_url(url, ignore_robots=ignore_robots))
    except RuntimeError:
        # No event loop exists — create one
        return asyncio.run(scrape_url(url, ignore_robots=ignore_robots))
