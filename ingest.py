"""
ingest.py — Phase 1: Ingestion Layer

Scrapes a list of Anna University department pages, strips boilerplate
(nav bars, footers), and saves clean text + metadata as JSON.

Usage:
    python ingest.py
Output:
    data/raw/<page_slug>.json   (one file per URL)
"""

import json
import logging
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

# ---- Config -----------------------------------------------------------

URLS = [
    "https://departments.auegov.ac.in/it",
    "https://departments.auegov.ac.in/it/coursesoffered",
    "https://departments.auegov.ac.in/it/academicschedule",
    "https://departments.auegov.ac.in/it/teaching",
    "https://departments.auegov.ac.in/it/nonteaching",
    "https://departments.auegov.ac.in/it/deptfacilities",
    "https://departments.auegov.ac.in/it/studentsassociation",
    # --- Added: more sibling pages discovered from the site nav ---
    "https://departments.auegov.ac.in/it/pgstudents",
    "https://departments.auegov.ac.in/it/ugstudents",
    "https://departments.auegov.ac.in/it/phdawarded",
    "https://departments.auegov.ac.in/it/journals",
    "https://departments.auegov.ac.in/it/conferences",
    "https://departments.auegov.ac.in/it/projects",
    "https://departments.auegov.ac.in/it/announcements",
    # To add more yourself: visit https://departments.auegov.ac.in/it,
    # check the nav bar for new links, and append them here in the same format.
]

# Every page on the site has the same <title>, which doesn't tell the search what a page
# is about. So these have the words that students use. Nobody gets to see them.
PAGE_TITLES = {
    "it": "Research thrust areas, vision, mission and numbers",
    "coursesoffered": "Courses offered: degree programs, bachelor (B.Tech.), master (M.Tech.)",
    "academicschedule": "Academic schedule: class, last working and exam dates",
    "teaching": "Teaching faculty, professors and project guides: designation, specialization, areas of interest",
    "nonteaching": "Non-teaching staff",
    "deptfacilities": "Labs and facilities",
    "studentsassociation": "Students' association",
    "pgstudents": "Postgraduate (PG) students",
    "ugstudents": "Undergraduate (UG) students",
    "phdawarded": "Ph.D.s awarded",
    "journals": "Journal papers: latest research papers published in journals by the faculty",
    "conferences": "Conference papers: latest research papers published at conferences by the faculty",
    "projects": "Research projects",
    "announcements": "Announcements and notifications",
}

OUTPUT_DIR = os.path.join("data", "raw")
REQUEST_TIMEOUT = 15  # seconds
DELAY_BETWEEN_REQUESTS = 1.5  # seconds — be polite to the server
USER_AGENT = "Mozilla/5.0 (compatible; AU-RAG-Bot/1.0; educational project)"
    

# Tags that are almost always boilerplate, not real content
STRIP_TAGS = ["script", "style", "nav", "footer", "header", "noscript", "iframe"]

# Text fragments that indicate boilerplate lines to drop (site-specific,
# tune this after inspecting your actual scraped output)
BOILERPLATE_SNIPPETS = [
    "All rights reserved",
    "Designed & Developed by",
    "Our Social Networks",
    "Useful Links",
    "Visit Count",
    "Modal title",
]
MAX_BOILERPLATE_LINE = 200  # never drop a long content line over a snippet match

REGISTER_NUMBER_RE = re.compile(r"\d{9,12}")
# Inside a line, stricter: a phone number never starts with 20, and a file name isn't a student
STUDENT_LINE_RE = re.compile(r"(?<![\d/])20\d{8}(?![\d.])")

DOCUMENT_EXTENSIONS = (".pdf", ".doc", ".docx", ".xls", ".xlsx")
MIN_PAGE_CHARS = 50


# ---- Core functions -----------------------------------------------------

def fetch_page(url: str) -> str:
    """Fetch raw HTML for a URL. Raises on network/HTTP errors."""
    headers = {"User-Agent": USER_AGENT}
    response = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.text


def drop_repeated_title(line: str) -> str:
    """The journal list prints every title twice: "Title, Journal, 2026 Title (2)". Keep the first."""
    year = re.search(r", \d{4} (?=.{20})", line)
    if year:
        first, second = line.find(line[year.end():year.end() + 20]), year.end()
        if first < year.start():
            same = len(os.path.commonprefix([line[first:], line[second:]]))
            return " ".join((line[:second] + line[second + same:]).split())
    return line


def clean_html_to_text(html: str, base_url: str = "") -> tuple[str, str]:
    """
    Strip boilerplate tags and return (title, cleaned_text).
    """
    soup = BeautifulSoup(html, "html.parser")

    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else "Untitled"

    for tag_name in STRIP_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # Keep document links (syllabus/timetable PDFs etc.) — students need them
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"])
        if urlparse(href).path.lower().endswith(DOCUMENT_EXTENSIONS):
            a.append(f" ({href})")

    # Keep each table row on one line, so "Name | Designation | Email" stays
    # together instead of being scattered into unrelated fragments
    for row in soup.find_all("tr"):
        if row.find("table"):
            continue  # layout table wrapping a real one
        cells = [" ".join(c.get_text(" ", strip=True).split()) for c in row.find_all(["td", "th"])]
        row.replace_with("\n" + " | ".join(c for c in cells if c) + "\n")

    # And for list items, such as the authors, title, conference and year of a paper
    for item in soup.find_all("li"):
        if not item.find("li"):
            item.replace_with("\n" + " ".join(item.get_text(" ").split()).rstrip(" .") + "\n")

    # The home page has each number above its label. In a row of those, the LLM
    # took the 39 of "19, PG Students, 39, Scholars" for the PG students
    for card in soup.select(".card_userdetails"):
        card.replace_with("\n" + " ".join(card.stripped_strings) + "\n")

    # One line per block of text, so boilerplate can be dropped line by line
    lines = [drop_repeated_title(" ".join(line.split())) for line in soup.get_text(separator="\n").splitlines()]
    cleaned_text = "\n".join(
        line for line in lines
        if line and not (
            len(line) < MAX_BOILERPLATE_LINE
            and any(snippet.lower() in line.lower() for snippet in BOILERPLATE_SNIPPETS)
        )
    )

    return title, cleaned_text


def summarize_roster(text: str) -> str:
    """
    Replace student lists (name / register number / programme) with counts.
    The site publishes them, but a chatbot shouldn't make classmates' register
    numbers searchable or send them to a third-party LLM.
    """
    # The site has name, number and programme on lines of their own. In a table or a list
    # they would be one line.
    lines = [
        line for line in text.splitlines()
        if REGISTER_NUMBER_RE.fullmatch(line) or not STUDENT_LINE_RE.search(line)
    ]
    numbers = [i for i, line in enumerate(lines) if REGISTER_NUMBER_RE.fullmatch(line)]
    if not numbers:
        return "\n".join(lines)

    programmes = Counter(lines[i + 1] for i in numbers if i + 1 < len(lines))
    dropped = {j for i in numbers for j in (i - 1, i, i + 1)}
    kept = [line for j, line in enumerate(lines) if j not in dropped]
    counts = ", ".join(f"{count} in {programme}" for programme, count in programmes.items())
    # The list and the home page don't agree (673 names, 887 students), so say which number is official
    kept.append(
        f"The list on this page has {len(numbers)} names: {counts}. They are not included here. "
        "The official number of students is the one on the department's home page.")
    return "\n".join(kept)


def url_to_slug(url: str) -> str:
    """Turn a URL into a filesystem-safe filename."""
    parsed = urlparse(url)
    path = parsed.path.strip("/").replace("/", "_")
    return path if path else "index"


def save_page(url: str, title: str, text: str) -> str:
    """Save a single page's data as JSON. Returns the output filepath."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    slug = url_to_slug(url)
    filepath = os.path.join(OUTPUT_DIR, f"{slug}.json")

    record = {
        "url": url,
        "title": title,
        "text": text,
        "char_count": len(text),
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    return filepath


def ingest_url(url: str) -> dict | None:
    """Fetch, clean, and save one URL. Returns the record dict, or None on failure."""
    try:
        logger.info(f"Fetching: {url}")
        html = fetch_page(url)
        title, text = clean_html_to_text(html, url)
        text = summarize_roster(text)
        title = PAGE_TITLES.get(url.rstrip("/").rsplit("/", 1)[-1], title)

        if len(text) < MIN_PAGE_CHARS:
            # Probably an error/maintenance page: keep the last good copy
            logger.warning(f"Very little content extracted from {url} ({len(text)} chars) — not saving")
            return None

        filepath = save_page(url, title, text)
        logger.info(f"Saved -> {filepath} ({len(text)} chars)")
        return {"url": url, "title": title, "char_count": len(text), "filepath": filepath}

    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to fetch {url}: {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error processing {url}: {e}")
        return None


def ingest_all() -> list[dict]:
    """Scrape every URL. Pages that fail twice keep their previous saved copy."""
    logger.info(f"Starting ingestion of {len(URLS)} URLs")
    pages = {}
    for attempt in range(2):  # the site is slow at times
        for url in URLS:
            if url not in pages and (pages or attempt == 0):  # no second try if the whole site is down
                if page := ingest_url(url):
                    pages[url] = page
                time.sleep(DELAY_BETWEEN_REQUESTS)  # be polite: don't hammer the server
    results = list(pages.values())

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logger.info(f"Ingestion complete: {len(results)}/{len(URLS)} pages succeeded")

    # Write a manifest summarizing what was scraped — useful for the next phase
    manifest_path = os.path.join(OUTPUT_DIR, "_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"Manifest saved -> {manifest_path}")
    return results


def main():
    ingest_all()


if __name__ == "__main__":
    main()
