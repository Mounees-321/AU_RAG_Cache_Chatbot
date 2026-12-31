"""
chunker.py — Phase 2: Chunking Layer

Reads the raw scraped JSON files from data/raw/, splits each page's text
into overlapping chunks, and saves them as a single JSON list ready for
embedding in Phase 2b (vectorstore.py).

Usage:
    python chunker.py
Input:
    data/raw/*.json          (produced by ingest.py)
Output:
    data/chunks/chunks.json  (list of chunk records)
"""

import glob
import hashlib
import json
import logging
import os
from urllib.parse import quote

try:
    # Newer LangChain versions (>=0.2) split this into its own package
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    # Older LangChain versions
    from langchain.text_splitter import RecursiveCharacterTextSplitter

from logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

# ---- Config -------------------------------------------------------------

RAW_DIR = os.path.join("data", "raw")
DOCUMENTS_DIR = "documents"  # curated PDFs / notes, served at /documents
OUTPUT_DIR = os.path.join("data", "chunks")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "chunks.json")

CHUNK_SIZE = 500       # target characters per chunk (roughly ~120-150 tokens)
CHUNK_OVERLAP = 75     # ~15% overlap, keeps context continuous across chunks
MIN_CHUNK_CHARS = 40   # smaller pieces are mostly headings: they stay with the text that follows


# ---- Core functions -------------------------------------------------------

def load_raw_pages(raw_dir: str) -> list[dict]:
    """Load every scraped page JSON file (skip the manifest)."""
    pages = []
    for filepath in glob.glob(os.path.join(raw_dir, "*.json")):
        if filepath.endswith("_manifest.json"):
            continue
        with open(filepath, "r", encoding="utf-8") as f:
            pages.append(json.load(f))
    return pages


def make_splitter() -> RecursiveCharacterTextSplitter:
    """
    RecursiveCharacterTextSplitter tries to split on paragraph breaks first,
    then sentences, then words — so chunks stay semantically coherent instead
    of cutting mid-sentence.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def merge_small_pieces(pieces: list[str]) -> list[str]:
    """
    A heading before a long paragraph becomes a piece of its own. Dropping those lost
    the names of two labs. A page with nothing else is dropped, though.
    """
    merged, small = [], ""
    for piece in pieces:
        piece = f"{small}\n{piece}".strip()
        small = piece if len(piece) < MIN_CHUNK_CHARS else ""
        if not small:
            merged.append(piece)
    if small and merged:
        merged[-1] += "\n" + small
    return merged


def chunk_page(page: dict, splitter: RecursiveCharacterTextSplitter) -> list[dict]:
    """
    Split one page's text into chunk records, each carrying metadata back
    to its source. This metadata is what lets the chatbot cite sources later.
    """
    text = page.get("text", "")
    if not text:
        logger.warning(f"Empty text for {page.get('url')} — skipping")
        return []

    chunk_records = []
    for i, chunk_text in enumerate(merge_small_pieces(splitter.split_text(text))):
        # The content hash makes an edited chunk a *new* id, which is how
        # vectorstore.sync_chunks() knows what to re-embed and what to delete.
        digest = hashlib.sha256(f"{page.get('title')}\n{chunk_text}".encode("utf-8")).hexdigest()[:12]
        chunk_id = f"{page.get('url')}::chunk{i}::{digest}"
        chunk_records.append({
            "chunk_id": chunk_id,
            "text": chunk_text,
            "source_url": page.get("url"),
            "source_title": page.get("title"),
            "chunk_index": i,
        })

    return chunk_records


def load_documents(documents_dir: str = DOCUMENTS_DIR) -> list[dict]:
    """
    Load curated files (PDF / Markdown / text) as page records. PDFs become one
    record per page so an answer can cite the exact page. The API serves this
    folder at /documents, which is what the citation links point to.
    """
    pages = []
    for filepath in sorted(glob.glob(os.path.join(documents_dir, "*"))):
        name = os.path.basename(filepath)
        stem, ext = os.path.splitext(name)
        if name.lower() == "readme.md":
            continue
        url = f"/documents/{quote(name)}"
        try:
            if ext.lower() == ".pdf":
                from pypdf import PdfReader

                for number, page in enumerate(PdfReader(filepath).pages, 1):
                    text = (page.extract_text() or "").strip()
                    if text:
                        pages.append({"url": f"{url}#page={number}", "title": f"{stem} (page {number})", "text": text})
            elif ext.lower() in (".md", ".txt"):
                with open(filepath, encoding="utf-8") as f:
                    pages.append({"url": url, "title": stem, "text": f.read()})
        except Exception as e:
            logger.error(f"Could not read document {name}: {e}")
    return pages


def build_chunks() -> list[dict]:
    """Chunk every scraped page and curated document."""
    splitter = make_splitter()
    all_chunks = []
    for page in load_raw_pages(RAW_DIR) + load_documents():
        chunks = chunk_page(page, splitter)
        logger.info(f"{page.get('url')} -> {len(chunks)} chunks")
        all_chunks.extend(chunks)
    return all_chunks


def main():
    all_chunks = build_chunks()
    if not all_chunks:
        logger.error(f"No chunks were produced — run ingest.py or add files to {DOCUMENTS_DIR}/")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved {len(all_chunks)} total chunks -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
