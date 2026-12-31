"""
test_generator.py — Unit tests for the generation layer.

The real Groq client is stubbed (see conftest.py + local fakes below) —
these tests verify OUR logic: context formatting, source deduplication,
insufficient-context detection, and retry/backoff behavior.
"""

import sys
import os
import types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest


def test_build_context_block_labels_sources_sequentially():
    from generator import build_context_block

    chunks = [
        {"source_url": "https://example.com/a", "text": "First chunk text"},
        {"source_url": "https://example.com/b", "text": "Second chunk text"},
    ]

    result = build_context_block(chunks)

    assert "[Source 1: https://example.com/a]" in result
    assert "[Source 2: https://example.com/b]" in result
    assert "First chunk text" in result
    assert "Second chunk text" in result


def test_build_context_block_handles_empty_chunks():
    from generator import build_context_block

    result = build_context_block([])

    assert result == "No context available."


def test_generate_answer_deduplicates_sources(monkeypatch):
    """Two chunks from the same URL should collapse to one source in the output."""
    import generator as g

    class FakeMessage:
        content = "Answer text [Source: https://example.com/it]"

    class FakeChoice:
        message = FakeMessage()

    class FakeResponse:
        choices = [FakeChoice()]

    class FakeCompletions:
        def create(self, **kwargs):
            return FakeResponse()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    monkeypatch.setattr(g, "get_groq_client", lambda: FakeClient())

    chunks = [
        {"chunk_id": "a", "text": "text a", "source_url": "https://example.com/it", "source_title": "IT"},
        {"chunk_id": "b", "text": "text b", "source_url": "https://example.com/it", "source_title": "IT"},
    ]

    result = g.generate_answer("some question", chunks)

    assert result["sources"] == ["https://example.com/it"]
    assert result["insufficient"] is False


def test_generate_answer_detects_insufficient_context(monkeypatch):
    import generator as g

    class FakeMessage:
        content = g.INSUFFICIENT_MARKER

    class FakeChoice:
        message = FakeMessage()

    class FakeResponse:
        choices = [FakeChoice()]

    class FakeCompletions:
        def create(self, **kwargs):
            return FakeResponse()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    monkeypatch.setattr(g, "get_groq_client", lambda: FakeClient())

    chunks = [{"chunk_id": "a", "text": "unrelated", "source_url": "https://x.com", "source_title": "X"}]
    result = g.generate_answer("unanswerable question", chunks)

    assert result["insufficient"] is True
    assert result["sources"] == []


def test_call_groq_with_retry_succeeds_after_transient_failures(monkeypatch):
    import generator as g

    monkeypatch.setattr(g, "RETRY_BACKOFF_SECONDS", 0.001)  # skip real sleep in tests

    call_count = {"n": 0}

    class FlakyCompletions:
        def create(self, **kwargs):
            call_count["n"] += 1
            if call_count["n"] < 3:
                raise Exception("rate limit exceeded")

            class FakeMessage:
                content = "Success"

            class FakeChoice:
                message = FakeMessage()

            class FakeResponse:
                choices = [FakeChoice()]

            return FakeResponse()

    class FakeChat:
        completions = FlakyCompletions()

    class FakeClient:
        chat = FakeChat()

    result = g._call_groq_with_retry(FakeClient(), [{"role": "user", "content": "hi"}])

    assert result == "Success"
    assert call_count["n"] == 3


def test_call_groq_with_retry_fails_fast_on_auth_error(monkeypatch):
    from exceptions import GenerationError
    import generator as g

    call_count = {"n": 0}

    class AuthFailCompletions:
        def create(self, **kwargs):
            call_count["n"] += 1
            raise Exception("401 invalid api key")

    class FakeChat:
        completions = AuthFailCompletions()

    class FakeClient:
        chat = FakeChat()

    with pytest.raises(GenerationError) as exc_info:
        g._call_groq_with_retry(FakeClient(), [{"role": "user", "content": "hi"}])

    assert exc_info.value.retryable is False
    assert call_count["n"] == 1  # must NOT retry auth failures


def test_get_groq_client_raises_configuration_error_without_api_key(monkeypatch):
    from exceptions import ConfigurationError
    import generator as g

    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ConfigurationError):
        g.get_groq_client()

# ---- Streaming ---------------------------------------------------------------

CHUNKS = [
    {"text": "a", "source_url": "https://x/1"},
    {"text": "b", "source_url": "https://x/2"},
    {"text": "c", "source_url": "https://x/1"},
]


def _client(create):
    return types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))


def _chunk(text, finish_reason=None):
    delta = types.SimpleNamespace(content=text)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=delta, finish_reason=finish_reason)])


def _stream(monkeypatch, pieces, finish_reason="stop", interval=0, context=None):
    """Run stream_answer against a fake Groq stream; returns (yielded text, result)."""
    import generator as g

    def create(**kwargs):
        def chunks():
            for piece in pieces:
                if isinstance(piece, Exception):
                    raise piece
                yield _chunk(piece)
            if finish_reason:
                yield _chunk(None, finish_reason)
        return chunks()

    monkeypatch.setattr(g, "get_groq_client", lambda: _client(create))
    monkeypatch.setattr(g, "RETRY_BACKOFF_SECONDS", 0)
    monkeypatch.setattr(g, "STREAM_INTERVAL", interval)

    out, run = [], g.stream_answer("q", context or CHUNKS)
    while True:
        try:
            out.append(next(run))
        except StopIteration as stop:
            return out, stop.value


def test_stream_yields_text_as_it_arrives(monkeypatch):
    out, result = _stream(monkeypatch, ["The ", None, "answer ", "[1]"])
    assert out == ["The ", "answer ", "[1]"]
    assert result["answer"] == "The answer [1]"
    assert result["sources"] == ["https://x/1"]  # the page it cites, not everything that was searched


def test_stream_never_leaks_the_insufficient_marker(monkeypatch):
    out, result = _stream(monkeypatch, ["INSUFF", "ICIENT", "_CONTEXT"])
    assert out == []
    assert result["insufficient"] is True


def test_stream_releases_text_that_only_looked_like_the_marker(monkeypatch):
    out, result = _stream(monkeypatch, ["Room I", "N 204"])
    assert "".join(out) == result["answer"] == "Room IN 204"


def test_stream_dropping_midway_is_an_error_not_an_answer(monkeypatch):
    out, result = _stream(monkeypatch, ["Partial", ConnectionError("dropped")])
    assert out == ["Partial"]
    assert result["error"] == "dropped"


def test_stream_retries_when_the_model_returns_nothing(monkeypatch):
    out, result = _stream(monkeypatch, [])
    assert out == []
    assert "empty response" in result["error"]


def test_a_model_that_used_all_its_tokens_on_thinking_is_told_to_think_less(monkeypatch):
    import generator as g

    monkeypatch.setattr(g.time, "sleep", lambda seconds: None)
    efforts, answers = [], iter([ConnectionError("a blip"), "", "Project A, Project B"])

    def create(reasoning_effort, **kwargs):
        efforts.append(reasoning_effort)
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        message = types.SimpleNamespace(content=answer)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message, finish_reason="stop")])

    assert g._call_groq_with_retry(_client(create), []) == "Project A, Project B"
    assert efforts == ["medium", "medium", "low"]


def test_chunks_of_one_page_share_a_citation_number():
    from generator import build_context_block

    block = build_context_block(CHUNKS)
    assert block.count("[Source 1: https://x/1]") == 2
    assert "[Source 2: https://x/2]" in block


@pytest.mark.parametrize("answer, noted", [
    ("- Paper 1 [2]\n- Paper 2 [2]\n- Paper 9 [2]", True),
    ("| Paper | Year |\n|---|---|\n| 1 | 2026 |\n| 9 | 2025 |", True),  # nothing cited: it can be from any page
    ("- Lab A [1]\n- Lab B [1]\n- Lab C [1]", False),  # from a page that was read whole
    ("The department has 887 students [2].", False),
])
def test_students_are_told_when_a_list_may_not_be_complete(monkeypatch, answer, noted):
    """The model called the part of a list that it was given all of the papers."""
    import generator as g

    chunks = [{"text": "Lab A\nLab B\nLab C, and more …", "source_url": "https://x/labs"},
              {"text": "Paper 1\nPaper 2\n…\nPaper 9", "source_url": "https://x/papers"}]
    monkeypatch.setattr(g, "get_groq_client", lambda: None)
    monkeypatch.setattr(g, "_call_groq_with_retry", lambda client, messages: answer)
    assert g.generate_answer("q", chunks)["answer"].endswith(g.LONG_PAGE_NOTE) == noted

    out, result = _stream(monkeypatch, list(answer), context=chunks)
    assert result["answer"].endswith(g.LONG_PAGE_NOTE) == noted and "".join(out) == result["answer"]


def test_no_chunks_means_no_llm_call(monkeypatch):
    import generator as g

    monkeypatch.setattr(g, "get_groq_client", lambda: None)
    assert g.generate_answer("q", [])["insufficient"] is True


def test_stream_that_just_stops_is_an_error_not_an_answer(monkeypatch):
    """A dropped connection ends the stream without an exception. Half an answer must not be cached."""
    _, result = _stream(monkeypatch, ["The last date is "], finish_reason=None)
    assert "error" in result


def test_answer_that_hits_the_length_limit_says_so(monkeypatch):
    out, result = _stream(monkeypatch, ["| a very long table"], finish_reason="length")
    assert "cut short" in result["answer"]
    assert "".join(out) == result["answer"]


def test_fast_tokens_are_sent_in_batches(monkeypatch):
    out, result = _stream(monkeypatch, ["word "] * 100, interval=60)
    assert len(out) == 2
    assert "".join(out).strip() == result["answer"]


def test_leaving_mid_answer_stops_the_model(monkeypatch):
    import generator as g

    closed = []

    def create(**kwargs):
        try:
            for _ in range(100):
                yield _chunk("word ")
        finally:
            closed.append(True)

    monkeypatch.setattr(g, "get_groq_client", lambda: _client(create))
    run = g.stream_answer("q", CHUNKS)
    next(run)
    run.close()
    assert closed == [True]


# ---- Rate limits ---------------------------------------------------------------

class RateLimited(Exception):
    status_code = 429

    def __init__(self, wait):
        super().__init__(f"Rate limit reached: Limit 8000, Used 7401. Try again in {wait}s")
        self.response = types.SimpleNamespace(headers={"retry-after": str(wait)})


def _limited_client(waits):
    """A client whose models are over their limit, for the ones in waits. Records the models called."""
    calls = []

    def create(model, **kwargs):
        calls.append(model)
        if model in waits:
            raise RateLimited(waits[model])
        message = types.SimpleNamespace(content="Answer")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message, finish_reason="stop")])

    return _client(create), calls


def test_rate_limited_model_is_skipped_without_waiting(monkeypatch):
    import generator as g

    monkeypatch.setattr(g.time, "sleep", lambda s: pytest.fail("must not wait") if s else None)
    client, calls = _limited_client({g.GROQ_MODEL: 600})

    assert g._call_groq_with_retry(client, []) == "Answer"
    assert g._call_groq_with_retry(client, []) == "Answer"
    # The second question doesn't ask the limited model again
    assert calls == [g.GROQ_MODEL, g.GROQ_FALLBACK_MODEL, g.GROQ_FALLBACK_MODEL]


def test_when_every_model_is_limited_students_are_told_how_long(monkeypatch):
    import generator as g

    client, calls = _limited_client({m: 600 for m in g.MODELS})
    monkeypatch.setattr(g, "get_groq_client", lambda: client)

    first, second = g.generate_answer("q", CHUNKS), g.generate_answer("q", CHUNKS)
    assert len(calls) == 2  # none for the second question
    for result in (first, second):
        assert 590 < result["retry_after"] <= 600
        assert "10 minutes" in result["answer"]


def test_short_rate_limit_is_waited_out(monkeypatch):
    import generator as g

    waited = []
    waits = {m: 3 for m in g.MODELS}
    client, calls = _limited_client(waits)

    def sleep(seconds):
        waited.append(seconds)
        if seconds:
            waits.clear()
            g._rate_limited_until.clear()

    monkeypatch.setattr(g.time, "sleep", sleep)
    assert g._call_groq_with_retry(client, []) == "Answer"
    assert 2.9 < max(waited) <= 3


def test_unreliable_model_is_asked_last(monkeypatch):
    import generator as g

    calls = []

    def create(model, **kwargs):
        calls.append(model)
        if model == g.GROQ_MODEL:
            raise TimeoutError("timed out")
        message = types.SimpleNamespace(content="Answer")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    client = _client(create)
    g._call_groq_with_retry(client, [])
    g._call_groq_with_retry(client, [])
    assert calls == [g.GROQ_MODEL, g.GROQ_FALLBACK_MODEL, g.GROQ_FALLBACK_MODEL]


# ---- Citations -----------------------------------------------------------------

@pytest.mark.parametrize("written, shown, sources", [
    ("A [1]. B [2].", "A [1]. B [2].", ["https://x/1", "https://x/2"]),
    # What gpt-oss really writes, whatever the prompt asks for
    ("A\u30101\u3011. B\u30102\u3011.", "A[1]. B[2].", ["https://x/1", "https://x/2"]),
    ("A \u30101\u2020L1-L4\u3011", "A [1]", ["https://x/1"]),
    ("A [Source 1]", "A [1]", ["https://x/1"]),
    ("A [Source 1: https://x/1]", "A [1]", ["https://x/1"]),
    ("A (Source 2) and B (Sources 2, 1)", "A [1] and B [1][2]", ["https://x/2", "https://x/1"]),
    ("A (2) in vol (1)", "A (2) in vol (1)", ["https://x/1", "https://x/2"]),
    ("A [1, 2]", "A [1][2]", ["https://x/1", "https://x/2"]),
    # Only cited pages are listed, and they are renumbered to match
    ("B [2]. A [1]. B [2].", "B [1]. A [2]. B [1].", ["https://x/2", "https://x/1"]),
    ("B \u30102\u3011", "B [1]", ["https://x/2"]),
    # Nothing cited: list what was searched
    ("A", "A", ["https://x/1", "https://x/2"]),
    # A source that doesn't exist
    ("A \u30109\u3011B", "A B", ["https://x/1", "https://x/2"]),
    # Not citations
    ("[Fees](https://x/fees) in [2024] at [10:30]", "[Fees](https://x/fees) in [2024] at [10:30]",
     ["https://x/1", "https://x/2"]),
])
def test_citations_match_the_listed_sources(monkeypatch, written, shown, sources):
    import generator as g

    monkeypatch.setattr(g, "get_groq_client", lambda: None)
    monkeypatch.setattr(g, "_call_groq_with_retry", lambda client, messages: written)
    result = g.generate_answer("q", CHUNKS)
    assert (result["answer"], result["sources"]) == (shown, sources)

    # Streamed one character at a time, students see exactly the same
    out, streamed = _stream(monkeypatch, list(written))
    assert (streamed["answer"], streamed["sources"]) == (shown, sources)
    assert "".join(out) == shown


def test_special_hyphens_and_spaces_become_plain(monkeypatch):
    out, result = _stream(monkeypatch, ["Mail a\u2011b@x.edu by 30\u201104\u20112099, Sem\u202f6"])
    assert result["answer"] == "Mail a-b@x.edu by 30-04-2099, Sem 6"
    assert "".join(out) == result["answer"]


@pytest.fixture
def new_years_eve(monkeypatch):
    from datetime import date

    import generator as g

    monkeypatch.setattr(g, "_today", lambda: date(2026, 12, 31))
    return g


def test_past_dates_are_marked_for_the_model(new_years_eve):
    text = "Classes end 30-04-2025 | Exams 05.01.2027 | Today 31/12/2026 | Room 99-99-2020 | Regulation 2023"
    _, user = new_years_eve._build_messages("q", [
        {"text": text, "source_url": "https://x"}, {"text": "Exams 28-04-2025", "source_url": "https://y"}])
    assert "https://x]\n" + text.replace("30-04-2025", "30-04-2025 (already over)") in user["content"]
    assert f"https://y]\n{new_years_eve.OLD_PAGE_NOTE}Exams 28-04-2025 (already over)" in user["content"]


@pytest.mark.parametrize("answer, outdated", [
    ("The last working day this semester is 30\u201104\u20112025.", True),
    ("Classes began on 06-01-2025 and end on 30-04-2025.", True),
    ("Classes began on 01-12-2026 and end on 30-04-2027.", False),
    ("The exam is today, 31-12-2026.", False),
    ("There are 887 students under Regulation 2023.", False),
])
def test_students_are_told_when_a_schedule_is_outdated(monkeypatch, new_years_eve, answer, outdated):
    """Even if the model calls it "this semester", which it does."""
    out, result = _stream(monkeypatch, list(answer))
    assert result["answer"].endswith(new_years_eve.PAST_DATES_NOTE) == outdated
    assert "".join(out) == result["answer"]

    monkeypatch.setattr(new_years_eve, "_call_groq_with_retry", lambda client, messages: answer)
    assert new_years_eve.generate_answer("q", CHUNKS)["answer"] == result["answer"]
