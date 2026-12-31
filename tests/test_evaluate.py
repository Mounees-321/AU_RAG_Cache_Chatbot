import pytest

import evaluate


def test_an_outage_is_reported_as_an_error_not_a_wrong_answer(monkeypatch):
    monkeypatch.setattr(evaluate.router, "route_and_answer", lambda q: {
        "answer": "Please try again.", "sources": [], "used_search": False, "error": "out of quota"})
    report = evaluate.run_evaluation()
    assert report["summary"]["errors"] == report["summary"]["total_questions"]
    evaluate.print_report(report)


@pytest.mark.parametrize("wait, asked, errors", [(20, 2, 0), (3600, 1, 1)])  # the limit per minute, and per day
def test_the_evaluation_waits_for_the_limit_per_minute(monkeypatch, wait, asked, errors):
    busy = {"answer": "Please try again.", "sources": [], "used_search": False, "error": "quota", "retry_after": wait}
    replies = [busy, {"answer": "887", "sources": [], "used_search": False}]
    slept = []
    monkeypatch.setattr(evaluate.router, "route_and_answer", lambda q: replies.pop(0))
    monkeypatch.setattr(evaluate.time, "sleep", slept.append)
    monkeypatch.setattr(evaluate, "EVAL_SET", evaluate.EVAL_SET[:1])

    summary = evaluate.run_evaluation()["summary"]
    assert (2 - len(replies), summary["errors"]) == (asked, errors)
    assert slept == [21] * (asked - 1) and summary["avg_response_time_seconds"] < 1


def test_keywords_match_whatever_spaces_and_hyphens_the_llm_uses():
    answer = "- Cyber\u2011Security\n- PG\u202fLab"
    assert evaluate.keyword_match(answer, ["Cyber security", "PG Lab"]) == (True, [])
    assert evaluate.keyword_match(answer, ["Hardware Lab"]) == (False, ["Hardware Lab"])
