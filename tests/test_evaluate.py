import evaluate


def test_an_outage_is_reported_as_an_error_not_a_wrong_answer(monkeypatch):
    monkeypatch.setattr(evaluate.router, "route_and_answer", lambda q: {
        "answer": "Please try again.", "sources": [], "used_search": False, "error": "out of quota"})
    report = evaluate.run_evaluation()
    assert report["summary"]["errors"] == report["summary"]["total_questions"]
    evaluate.print_report(report)
