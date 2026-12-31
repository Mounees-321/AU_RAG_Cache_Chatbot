# Ask AU IT: Anna University IT Department Chatbot

A chatbot students can use to ask about the Anna University IT department. It
answers from the department's own web pages with citations, falls back to live
web search when the pages don't have the answer, and reuses earlier answers
through a semantic cache to stay within a free LLM quota.

**Stack:** FastAPI, ChromaDB, Groq, ONNX Runtime, Redis (optional). One
container, one port, about 300 MB of RAM with re-ranking off.

## Features

For students:
- Streaming answers with numbered links to the source pages
- Follow-up questions ("what about PG?"), chat saved on the device
- Questions in Tamil, Hindi and other Indian languages, answered in English
- Clear labels for department answers, web answers and saved answers
- Attendance, GPA and CGPA calculators, computed in the browser rather than by the LLM
- Mobile layout, dark mode, voice input where the browser supports it

For maintainers:
- Pages are re-scraped every 12 hours; only changed text is re-indexed
- Drop syllabus PDFs or notes into [`documents/`](documents/README.md) to teach it more
- Ratings and unanswered questions are recorded, so you can see what's missing
- When many students ask the same thing at once, the LLM is asked only once
- Keeps working when Groq, Redis, the search engines or the department site fail

## How a question is answered

```
question ─► follow-up or not in English? rewrite as a standalone English question
         ─► semantic cache ── hit ──────────────────────────► answer
                 │ miss
                 ▼
         hybrid search (vector + keyword) ─► re-rank ─► Groq ─► answer + cache
                                                         │ not in the pages
                                                         ▼
                                             web search ─► Groq ─► answer + cache (1 h)
```

The search looks through small pieces of text and takes the best eight. Groq then gets
more of the pages they are on: all of the page that matches most, all of short pages, and
the top of the others, up to 8,000 characters.
Saved answers last a day at most and are dropped at midnight, or as soon as the pages change.

## Run locally

```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                # then set GROQ_API_KEY (free: console.groq.com/keys)
uvicorn main:app --reload
```

Open http://127.0.0.1:8000. The first start downloads the models and scrapes the
department pages in the background, which takes a minute or two. API docs are at `/docs`.

`streamlit run app.py` still works as an alternative frontend; it needs the API running.

## Deploy

### Render (free)

1. Push this repository to GitHub.
2. In Render, choose **New → Blueprint** and select the repository. `render.yaml` sets everything up.
3. Enter your `GROQ_API_KEY` when asked.

The free plan sleeps after 15 idle minutes, and the next visitor waits about a minute.
Its disk is temporary, so ratings are lost when it sleeps. The in-memory cache is too,
unless you set `REDIS_URL` to a Redis with vector search, such as a Redis Cloud
database. Render's own Key Value service has no vector search. Render itself advises
against the free plan for production, so use a paid instance once students rely on it.

### Any server with Docker

```bash
cp .env.example .env                # set GROQ_API_KEY
docker compose up --build -d
```

This includes Redis and serves port 8000. Put it behind a reverse proxy with HTTPS
(voice input and the Copy button need HTTPS).

### If the host can't reach the department site

Some university sites block foreign or cloud addresses. If the page header keeps saying
"Department pages unavailable", scrape from your own computer and ship the result:

```bash
python ingest.py
git add -f data/raw && git commit -m "Add department page snapshot"
```

Run one worker process only: rate limits, the in-memory cache and the refresh
schedule live in that process.

### Before you share it with students

- **LLM quota.** Groq's free plan allows 200,000 tokens a day for each model (December
  2026). A question uses about 2,500 and the app has two models, so about 160 *new*
  questions a day get an answer.
  Repeated questions come from the cache and cost nothing. There is a limit per minute
  too: when 40 students ask 40 different new questions at once, about seven get an answer
  and the others are told how long to wait. For a whole department, add billing at Groq.
- **Web search** uses public search engines without a key, and they often refuse cloud
  servers. The chatbot then says that a web search didn't help. The reliable fix is to
  add what's missing to [`documents/`](documents/README.md).
- **Old pages.** The chatbot only knows what the department publishes. If a schedule on
  the site is from a past semester, it says so instead of guessing.

## Configuration

All settings are environment variables, documented in [`.env.example`](.env.example).
Only `GROQ_API_KEY` is required.

**Cache threshold.** `SEMANTIC_CACHE_THRESHOLD` is a cosine distance, so lower is
stricter. Distance alone is not enough: "is there a lab on Monday" and "on Tuesday" are
only 0.04 apart. A cached answer is therefore reused only if both questions also use the
same important words. Words that don't matter are listed in `_FILLER`, and different ways
to say the same thing in `_SAME_MEANING`, both in `semantic_cache.py`.

## Maintain

Set `ADMIN_TOKEN` (Render generates one), then:

```bash
curl -H "Authorization: Bearer $ADMIN_TOKEN" https://your-app/admin/feedback          # what it couldn't answer
curl -X POST -H "Authorization: Bearer $ADMIN_TOKEN" https://your-app/admin/refresh   # re-scrape now
```

A refresh runs in the background for a minute or more. `/status` shows `"refreshing": true`
until it is done.

The image is built with the exact package versions in `constraints.txt`, so a new release
of a library can't break a deploy. The file explains how to upgrade them.

To index more pages, add them to `URLS` in `ingest.py`.

Questions are written to the logs and to `data/feedback.db`, without names or addresses.
They are also sent to Groq and, for web answers, to a search engine.

## Test and evaluate

```bash
python -m pytest -q       # offline, no keys needed
python evaluate.py        # live pipeline against eval_qa_set.py
```

Run the evaluation with `SEMANTIC_CACHE_ENABLED=false` so it measures the pipeline
rather than the cache. On Groq's free plan it takes a few minutes, because it waits
whenever the limit per minute is reached. Extend `eval_qa_set.py` with real student
questions before quoting any accuracy figure.

## Files

| File | Purpose |
|---|---|
| `main.py` | Web service: chat page, API, streaming, admin |
| `router.py` | Decides between cache, knowledge base and web search |
| `generator.py` | Prompts and Groq calls |
| `semantic_cache.py` | Redis or in-memory semantic cache |
| `knowledge.py` | Scheduled knowledge-base refresh |
| `ingest.py`, `chunker.py`, `vectorstore.py`, `reranker.py` | Scrape, split, index and search, re-rank |
| `embeddings.py` | Shared embedding model |
| `feedback.py`, `rate_limit.py` | Ratings and gaps, quota protection |
| `static/`, `app.py` | Student page, optional Streamlit frontend |

## Troubleshooting

| Problem | Fix |
|---|---|
| Header says the server has no LLM key | Set `GROQ_API_KEY` and restart |
| "Department pages unavailable" | See [the snapshot steps](#if-the-host-cant-reach-the-department-site) |
| Logs say "using the in-memory semantic cache" | Expected without Redis, or if your Redis has no search module |
| Out-of-memory restarts | Set `RERANK_ENABLED=false` |
| "Reached its limit for new questions" | Groq's daily quota is used up: see [above](#before-you-share-it-with-students) |
| "The answer service isn't responding" | Groq is down or `GROQ_MODEL` was retired: the log says which |
