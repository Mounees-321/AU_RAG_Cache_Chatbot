"""
test_knowledge.py — Scraping, curated documents and knowledge-base refresh.
"""

import pytest

import chunker
import ingest
import knowledge
import vectorstore


class FakeCollection:
    """The subset of a Chroma collection that vectorstore.py uses."""

    def __init__(self):
        self.rows = {}

    def count(self):
        return len(self.rows)

    def get(self, include):
        ids = list(self.rows)
        return {"ids": ids, "documents": [self.rows[i][0] for i in ids], "metadatas": [self.rows[i][1] for i in ids]}

    def upsert(self, ids, documents, embeddings, metadatas):
        self.rows.update({i: (d, m) for i, d, m in zip(ids, documents, metadatas)})

    def delete(self, ids):
        for i in ids:
            del self.rows[i]


@pytest.fixture
def collection(monkeypatch):
    fake = FakeCollection()
    monkeypatch.setattr(vectorstore, "_collection", fake)
    monkeypatch.setattr(vectorstore, "_keyword_index", None)
    return fake


def _chunks(url, text):
    return chunker.chunk_page({"url": url, "title": "T", "text": text}, chunker.make_splitter())


OLD = "The head of the department is Dr. Old, who can be reached in room 101."
NEW = "The head of the department is Dr. New, who can be reached in room 202."


def test_edited_page_replaces_its_old_text(collection):
    vectorstore.sync_chunks(_chunks("https://x/it", OLD))
    result = vectorstore.sync_chunks(_chunks("https://x/it", NEW))

    assert result == {"added": 1, "removed": 1, "total": 1}
    assert [doc for doc, _ in collection.rows.values()] == [NEW]


def test_unchanged_pages_are_not_embedded_again(collection):
    vectorstore.sync_chunks(_chunks("https://x/it", OLD))
    assert vectorstore.sync_chunks(_chunks("https://x/it", OLD)) == {"added": 0, "removed": 0, "total": 1}


def test_empty_scrape_keeps_the_knowledge_base(collection):
    vectorstore.sync_chunks(_chunks("https://x/it", OLD))
    assert vectorstore.sync_chunks([])["total"] == 1


def test_keyword_search_finds_exact_course_codes(collection):
    vectorstore.sync_chunks(
        _chunks("https://x/a", "IT5401 Operating Systems is taught in the fourth semester.")
        + _chunks("https://x/b", "IT5402 Computer Networks is taught in the fourth semester.")
    )
    assert vectorstore.keyword_search("what is IT5402", 5)[0]["source_url"] == "https://x/b"


def test_refresh_clears_cached_answers_only_when_content_changed(collection, monkeypatch):
    chunks = _chunks("https://x/it", OLD)
    monkeypatch.setattr(ingest, "ingest_all", lambda: [{"url": "https://x/it"}])
    monkeypatch.setattr(chunker, "build_chunks", lambda: chunks)
    knowledge.refresh()

    cache = knowledge.semantic_cache
    cache.store("who is the hod", "Dr. Old")
    knowledge.refresh()
    assert cache.check("who is the hod")

    monkeypatch.setattr(chunker, "build_chunks", lambda: _chunks("https://x/it", NEW))
    knowledge.refresh()
    assert cache.check("who is the hod") is None


def test_html_cleaning_keeps_rows_and_documents_and_drops_boilerplate():
    title, text = ingest.clean_html_to_text(
        """<html><head><title>Staff</title></head><body><nav>Menu</nav>
        <table><tr><th>Name</th><th>Post</th></tr><tr><td>Dr. A</td><td>Professor</td></tr></table>
        <p>See the <a href="/files/syllabus.pdf">syllabus</a>.</p>
        <div>Visit Count 123</div></body></html>""",
        "https://x.edu/it/teaching",
    )
    assert title == "Staff"
    assert "Dr. A | Professor" in text.splitlines()
    assert "https://x.edu/files/syllabus.pdf" in text
    assert "Visit Count" not in text and "Menu" not in text


def test_error_page_does_not_overwrite_a_good_copy(monkeypatch):
    monkeypatch.setattr(ingest, "fetch_page", lambda url: "<p>Down</p>")
    monkeypatch.setattr(ingest, "save_page", lambda *a: pytest.fail("must not save"))
    assert ingest.ingest_url("https://x/it") is None


def test_curated_documents_are_loaded_with_public_links(tmp_path):
    (tmp_path / "README.md").write_text("not indexed")
    (tmp_path / "exam rules.txt").write_text("Bring your hall ticket.")
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")

    pages = chunker.load_documents(str(tmp_path))
    assert [(p["url"], p["text"]) for p in pages] == [("/documents/exam%20rules.txt", "Bring your hall ticket.")]


def test_student_lists_become_counts():
    text = "PG Students\nAll Year\nStudent One\n9000000001\nI.T (F)\nStudent Two\n9000000002\nI.T (F)\nStudent Three\n9000000003\nA.I (F)"
    summary = ingest.summarize_roster(text)

    assert "lists 3 students: 2 in I.T (F), 1 in A.I (F)" in summary
    assert "PG Students" in summary
    assert "Student One" not in summary and "9000000001" not in summary


def test_pages_without_a_roster_are_unchanged():
    text = "Phone\n044 2251 6020/6021\nIT7312 Object Oriented Programming"
    assert ingest.summarize_roster(text) == text
