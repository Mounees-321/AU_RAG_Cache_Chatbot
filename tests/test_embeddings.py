import threading

import embeddings

real_embed = embeddings.embed  # conftest.py replaces it during each test


def test_a_question_does_not_wait_for_a_re_index(monkeypatch):
    """A small instance needs up to a minute to embed the department pages again."""
    page_started, finish_page, answered = threading.Event(), threading.Event(), threading.Event()

    def model(texts):
        if texts == ["page"]:
            page_started.set()
            finish_page.wait(10)
        return [[1.0]]

    monkeypatch.setattr(embeddings, "_model", model)
    threading.Thread(target=real_embed, args=(["page"],), daemon=True).start()
    assert page_started.wait(5)
    threading.Thread(target=lambda: (real_embed(["question"]), answered.set()), daemon=True).start()
    in_time = answered.wait(2)
    finish_page.set()
    assert in_time
