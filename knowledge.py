"""
knowledge.py — Builds the knowledge base and keeps it fresh.

One refresh = scrape the department pages, add curated files from documents/,
and sync the vector store. The API runs this in the background at startup and
every KB_REFRESH_HOURS, so new announcements appear without a redeploy.

Usage (manual build):
    python knowledge.py
"""

import logging
import os
import threading
import time

from dotenv import load_dotenv

import chunker
import embeddings
import ingest
import reranker
import semantic_cache
import vectorstore
from logging_config import setup_logging

load_dotenv()
setup_logging()
logger = logging.getLogger(__name__)

REFRESH_HOURS = float(os.getenv("KB_REFRESH_HOURS", "12"))  # 0 disables scheduled refreshes
RETRY_SECONDS = 15 * 60  # wait after a refresh where a page could not be read
MAX_RETRIES = 4  # then a page is probably gone for good: don't read all the others so often
STARTUP_DELAY = 30  # seconds; leaves a slow instance's CPU to the visitor who woke it up

_refresh_lock = threading.Lock()
_status = {"refreshing": False, "last_refreshed": None, "pages_scraped": None}


def status() -> dict:
    return dict(_status)


def refresh() -> dict | None:
    """Rebuild the knowledge base. Returns None if a refresh is already running."""
    if not _refresh_lock.acquire(blocking=False):
        return None
    _status["refreshing"] = True
    try:
        if vectorstore.count() == 0:
            # Get whatever is on disk searchable before the slow scrape
            vectorstore.sync_chunks(chunker.build_chunks())

        pages = ingest.ingest_all()
        result = vectorstore.sync_chunks(chunker.build_chunks())
        if result["added"] or result["removed"]:
            semantic_cache.clear()  # cached answers may now be out of date

        _status["pages_scraped"] = len(pages)
        if pages:
            _status["last_refreshed"] = time.time()
        return {**result, "pages_scraped": len(pages)}
    finally:
        _status["refreshing"] = False
        _refresh_lock.release()


def _refresh_loop() -> None:
    try:
        embeddings.embed_query("warm up")
        reranker.warm_up()
        if vectorstore.count() > 0:  # there is something to answer from already
            time.sleep(STARTUP_DELAY)
    except Exception as e:
        logger.warning(f"Could not warm up the models: {e!r}")
    incomplete = 0  # refreshes in a row
    while True:
        try:
            result = refresh()
        except Exception:
            logger.exception("Knowledge base refresh failed — will retry")
            result = None
        if REFRESH_HOURS <= 0:
            return
        pages = result["pages_scraped"] if result else 0
        incomplete = incomplete + 1 if pages < len(ingest.URLS) else 0
        retry = incomplete and (not pages or incomplete <= MAX_RETRIES)
        time.sleep(RETRY_SECONDS if retry else REFRESH_HOURS * 3600)


def start_background_refresh() -> None:
    threading.Thread(target=_refresh_loop, name="kb-refresh", daemon=True).start()


if __name__ == "__main__":
    print(refresh())
