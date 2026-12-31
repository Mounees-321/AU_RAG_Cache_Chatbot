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


def test_keyword_search_treats_plurals_alike(collection):
    vectorstore.sync_chunks(_chunks("https://x/a", "Dr. A is a Professor and works on the blockchain project of the lab."))
    assert vectorstore.keyword_search("which professors have projects", 5)


def test_a_page_title_counts_although_every_chunk_repeats_it(collection):
    """"What has the department published?" found every page but the list of papers: with the
    title in all its chunks, "papers" looked like a word that says nothing."""
    papers = "\n".join(f"A. Author, Something about topic {n}, Journal of Long Titles, 2024" for n in range(60))
    chunks = chunker.chunk_page(
        {"url": "https://x/papers", "title": "Research papers", "text": papers}, chunker.make_splitter())
    assert len(chunks) > 8
    for thing in ("labs", "teachers", "courses", "projects", "scholars", "servers", "halls", "clubs"):
        chunks += _chunks(f"https://x/{thing}", f"The department has many {thing}, and they are open to all students.")
    vectorstore.sync_chunks(chunks)
    for question in ("What has the department published?", "publications of the department", "department articles"):
        assert vectorstore.keyword_search(question, 1)[0]["source_url"] == "https://x/papers", question


LETTERS = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]
LABS = "\n".join(
    f"Lab {name}\nThis lab is on floor {n}. It has {n}0 computers. It also includes a switch and a data server for "
    f"the students who work on their projects there. Ask the lab assistant for the timings of lab {name}."
    for n, name in enumerate(LETTERS, 1))


def test_the_model_reads_the_whole_page_of_the_best_hit(collection):
    """It listed only the labs whose names were in the chunks that were found."""
    vectorstore.sync_chunks(_chunks("https://x/labs", LABS) + _chunks("https://x/hod", OLD))
    assert len(collection.rows) > 4
    lab = vectorstore.keyword_search("lab beta", 1)
    hod = vectorstore.keyword_search("head of the department", 1)

    context = vectorstore.read_pages(lab + hod)
    assert [(c["source_url"], c["text"]) for c in context] == [("https://x/labs", LABS), ("https://x/hod", OLD)]
    assert vectorstore.read_pages([]) == []


def test_small_pages_are_read_whole_wherever_they_are_found(collection):
    """"Who can guide me in computer vision?" found one of the two teachers: the best hit was on another page."""
    faculty = "\n".join(f"Dr. {name}\nProfessor\nComputer Vision and {name} Networks, taught for years" for name in LETTERS)
    vectorstore.sync_chunks(_chunks("https://x/hod", OLD) + _chunks("https://x/teaching", faculty))
    one = vectorstore.keyword_search("Gamma networks", 1)
    assert len(one[0]["text"]) < len(faculty) <= vectorstore.SMALL_PAGE_CHARS

    context = vectorstore.read_pages(vectorstore.keyword_search("head of the department", 1) + one)
    assert context[1]["text"] == faculty


PAPERS = [f"A. Author, Paper number {n} about something that is worth a look, Journal of Long Titles, {2026 - n // 50}"
          for n in range(200)]


def test_the_top_of_a_long_page_is_read_wherever_it_is_found(collection):
    """The heading says what the page is about, and the newest papers come first."""
    vectorstore.sync_chunks(_chunks("https://x/hod", OLD) + _chunks("https://x/papers", "\n".join(["Papers", *PAPERS])))
    hits = vectorstore.keyword_search("head of the department", 1) + vectorstore.keyword_search("paper number 150", 1)
    text = vectorstore.read_pages(hits)[1]["text"]
    assert text.startswith("Papers\n" + PAPERS[0]) and "\n…\n" in text and PAPERS[150] in text
    assert len(text) < 1600  # and not more than that


def test_a_page_with_half_of_the_hits_is_read_whole(collection):
    """Matches on other pages left no room for the whole list of research areas."""
    areas = "\n".join(f"{name}\n" + f"The area {name} has more to it than fits into a few words. " * 11 for name in LETTERS)
    areas_chunks, paper_chunks = _chunks("https://x/areas", areas), _chunks("https://x/papers", "\n".join(PAPERS))
    vectorstore.sync_chunks(areas_chunks + paper_chunks)

    many = vectorstore.read_pages(paper_chunks[20:23] + areas_chunks[4:9])
    assert all(f"The area {name}" in many[1]["text"] for name in LETTERS) and "…" not in many[1]["text"]
    few = vectorstore.read_pages(paper_chunks[20:25] + areas_chunks[6:9])[1]["text"]
    assert few.startswith("Alpha\n") and "\n…\n" in few and areas_chunks[6]["text"] in few  # its top and best hit


def test_every_chunk_that_was_found_is_read(collection):
    """"What is there on the third floor?" found the right chunk, but the top of other pages took its place."""
    pages = [_chunks(f"https://x/{name}", "\n".join(f"{name}: {line}" for line in PAPERS)) for name in LETTERS[:4]]
    vectorstore.sync_chunks([chunk for page in pages for chunk in page])
    hits = pages[0][10:14] + pages[1][20:22] + pages[2][30:31] + pages[3][40:41]
    context = "\n".join(c["text"] for c in vectorstore.read_pages(hits))
    assert [hit["text"] in context for hit in hits] == [True] * 8
    assert len(context) > vectorstore.CONTEXT_CHARS - 600  # and as much else as fits


def test_there_is_room_for_the_second_list_of_papers(collection):
    """"What did the department publish this year?" gave the new journal papers, but not the conference papers."""
    journals, conferences = "\n".join(PAPERS[:80]), "\n".join(line.replace("Journal", "Conference") for line in PAPERS[:80])
    journal_chunks, conference_chunks = _chunks("https://x/journals", journals), _chunks("https://x/conferences", conferences)
    vectorstore.sync_chunks(journal_chunks + conference_chunks)
    assert 7000 < len(journals) < vectorstore.CONTEXT_CHARS

    both = vectorstore.read_pages(journal_chunks[5:12] + conference_chunks[9:10])
    assert [c["text"].startswith(page[:500]) for c, page in zip(both, (journals, conferences))] == [True, True]
    assert vectorstore.read_pages(journal_chunks[5:13])[0]["text"] == journals  # nothing else was found


@pytest.mark.parametrize("question, page", [
    ("who teaches here?", "teaching"), ("teachers", "teaching"), ("the infrastructure", "facilities")])
def test_other_words_for_the_same_thing(collection, question, page):
    vectorstore.sync_chunks(_chunks("https://x/teaching", "Teaching faculty with their areas of interest")
                            + _chunks("https://x/facilities", "Labs and facilities on the second and third floor"))
    assert [hit["source_url"] for hit in vectorstore.keyword_search(question, 5)] == [f"https://x/{page}"]


def test_words_like_list_all_are_not_searched_for(collection):
    vectorstore.sync_chunks(
        _chunks("https://x/students", "The list of all students shows all the names and details. Give or tell nothing.")
        + _chunks("https://x/papers", "Papers of the department since the year 2000"))
    hits = vectorstore.keyword_search("List all the papers. Show me, tell me or give me all names and details!", 5)
    assert [hit["source_url"] for hit in hits] == ["https://x/papers"]


def test_a_long_page_is_read_from_the_top_and_around_the_hits(collection):
    vectorstore.sync_chunks(_chunks("https://x/papers", "\n".join(PAPERS)))
    text = vectorstore.read_pages(vectorstore.keyword_search("paper number 150", 1))[0]["text"]

    assert text.startswith(PAPERS[0] + "\n" + PAPERS[1])
    assert PAPERS[150] in text and PAPERS[199] not in text
    assert text.count("\n…\n") == 1 and text.endswith("\n…")  # what's in between and what follows was left out
    assert vectorstore.CONTEXT_CHARS - 600 < len(text) <= vectorstore.CONTEXT_CHARS


def test_hits_are_kept_while_the_site_is_read_again(collection):
    """New chunks are searchable before the list of pages is up to date."""
    vectorstore.sync_chunks(_chunks("https://x/hod", OLD))
    new = {**_chunks("https://x/hod", NEW)[0], "chunk_id": "new"}
    other = {**new, "chunk_id": "other", "source_url": "https://x/new-page"}
    context = vectorstore.read_pages([new, other])
    assert [NEW in c["text"] for c in context] == [True, True]


@pytest.mark.parametrize("chunks, page", [
    (["Dr. A\nProfessor\nDr. B", "Dr. B\nReader"], "Dr. A\nProfessor\nDr. B\nReader"),   # overlap
    (["a disk of 500GB", ". It also has"], "a disk of 500GB. It also has"),               # split between sentences
    (["The lab has data", "and servers"], "The lab has data\nand servers"),               # the same letter is no overlap
    (["the database", "base stations"], "the database\nbase stations"),
])
def test_pages_are_put_back_together(chunks, page):
    assert vectorstore._join(chunks) == page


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


@pytest.mark.parametrize("line, kept", [
    ("A. Bee, Deep nets for crops: a survey, J. Farms, 2026 Deep nets for crops: a survey (2) : pp1-9",
     "A. Bee, Deep nets for crops: a survey, J. Farms, 2026 (2) : pp1-9"),
    ("The labs opened in June, 2025 and are used by the students every day",) * 2,
])
def test_titles_printed_twice_are_kept_once(line, kept):
    assert ingest.clean_html_to_text(f"<li>{line}</li>")[1] == kept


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


def test_a_paper_is_one_line():
    """On separate lines, the LLM took the authors of one paper for those of the next, or left out the journal."""
    html = """<ol class="list"><li>A. Bee,
        Deep nets for crops,
        <i>J. Farms</i>, 2026 : pp1-9 <a href="https://doi.org/1"><i></i></a> .</li>
        <li>C. Dee, Networks, Chennai (2025) .</li></ol>"""
    assert ingest.clean_html_to_text(html)[1].splitlines() == [
        "A. Bee, Deep nets for crops, J. Farms , 2026 : pp1-9", "C. Dee, Networks, Chennai (2025)"]


def test_a_number_stays_with_its_label():
    card = '<div class="card_userdetails"><h2>{}</h2> <p>{}</p></div>'
    html = card.format(19, "PG Students") + card.format(39, "Scholars")
    assert ingest.clean_html_to_text(html)[1] == "19 PG Students\n39 Scholars"


def test_a_page_that_fails_gets_a_second_try(monkeypatch, tmp_path):
    """The home page timed out while the image was built, so the chatbot didn't know the head of the department."""
    monkeypatch.setattr(ingest, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(ingest.time, "sleep", lambda seconds: None)
    answers = {"a": ["A"], "b": [None, "B"], "c": ["C"], "d": [None, None]}
    monkeypatch.setattr(ingest, "URLS", list(answers))
    monkeypatch.setattr(ingest, "ingest_url", lambda url: answers[url].pop(0))
    assert ingest.ingest_all() == ["A", "C", "B"]
    assert not any(answers.values())

    tried = []
    monkeypatch.setattr(ingest, "ingest_url", tried.append)  # the whole site is down
    assert ingest.ingest_all() == [] and tried == ["a", "b", "c", "d"]


@pytest.mark.parametrize("pages, minutes", [
    ([14, 14], [720, 720]),
    ([13, 14, 13], [15, 720, 15]),              # one page is missing: soon again
    ([13] * 7, [15, 15, 15, 15, 720, 720, 720]),  # it seems to be gone for good
    ([0] * 7, [15] * 7),                        # the site is down
    ([None, 14], [15, 720]),                    # someone else is refreshing
])
def test_missing_pages_are_read_again_soon(monkeypatch, pages, minutes):
    class Enough(BaseException):
        pass

    waits, results = [], iter(pages)

    def sleep(seconds):
        waits.append(seconds / 60)
        if len(waits) == len(pages):
            raise Enough

    monkeypatch.setattr(knowledge, "refresh", lambda: (n := next(results)) and {"pages_scraped": n})
    monkeypatch.setattr(knowledge.embeddings, "embed_query", lambda text: None)
    monkeypatch.setattr(knowledge.vectorstore, "count", lambda: 0)
    monkeypatch.setattr(knowledge.time, "sleep", sleep)
    assert len(ingest.URLS) == 14 and knowledge.REFRESH_HOURS == 12
    with pytest.raises(Enough):
        knowledge._refresh_loop()
    assert waits == minutes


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

    assert "has 3 names: 2 in I.T (F), 1 in A.I (F)" in summary
    assert "PG Students" in summary
    assert "Student One" not in summary and "9000000001" not in summary


@pytest.mark.parametrize("html", [
    "<table><tr><td>1</td><td>Student One</td><td>2000000001</td><td>I.T (F)</td></tr></table>",
    "<ul><li><b>Student One</b> <span>2000000001</span> <span>I.T (F)</span></li></ul>",
    "<p>Student One - 2000000001</p>",
])
def test_students_are_left_out_in_any_layout(html):
    text = "<h1>UG Students</h1>" + html + "<p>Office: 9000000001</p><a href='/20000000019.pdf'>List of holidays</a>"
    text = ingest.summarize_roster(ingest.clean_html_to_text(text, "https://x.edu")[1])
    assert text.splitlines() == [
        "UG Students", "Office: 9000000001", "List of holidays", "(https://x.edu/20000000019.pdf)"]


def test_pages_without_a_roster_are_unchanged():
    text = "Phone\n044 2251 6020/6021\nIT7312 Object Oriented Programming"
    assert ingest.summarize_roster(text) == text
