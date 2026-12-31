"""
main.py — Phase 7: Web service

One FastAPI app serves everything on one port: the student chat page at /,
the JSON + streaming API, and the curated documents that answers cite.

Usage:
    uvicorn main:app --reload
    # chat page: http://127.0.0.1:8000      API docs: http://127.0.0.1:8000/docs

Run a single worker: rate limits, the in-memory cache and the knowledge-base
refresh live in this process.
"""

import hmac
import json
import logging
import math
import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

import anyio
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import MutableHeaders

import feedback
import knowledge
import rate_limit
import router
import semantic_cache
import vectorstore
from exceptions import ConfigurationError
from logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(HERE, "static")
DOCUMENTS_DIR = os.path.join(HERE, "documents")

CONFIG_ERROR = "Server configuration error. Please contact the administrator."
UNEXPECTED_ERROR = "An unexpected error occurred while processing your question."

MAX_REQUEST_BYTES = 300_000  # the longest valid question and history fit; a huge body would exhaust memory

# Answering takes seconds, nearly all of it waiting for the LLM. These threads
# are separate from the default ones, so that a rush of questions can't stop
# pages, files and health checks from being served.
MAX_CONCURRENT_QUESTIONS = 100
_question_threads = anyio.CapacityLimiter(MAX_CONCURRENT_QUESTIONS)

# Hosts check /health every few seconds, which would bury everything else
logging.getLogger("uvicorn.access").addFilter(lambda record: " /health HTTP/" not in record.getMessage())


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.getenv("GROQ_API_KEY"):
        logger.error("GROQ_API_KEY is not set — questions will fail until it is configured")
    knowledge.start_background_refresh()
    yield


app = FastAPI(
    title="Anna University IT Dept — Agentic RAG API",
    description="Ask questions about the Anna University IT department. "
                "Falls back to live web search when the knowledge base is insufficient.",
    version="2.0.0",
    lifespan=lifespan,
    max_body_size=MAX_REQUEST_BYTES,
)

app.add_middleware(GZipMiddleware, minimum_size=1000)  # leaves event streams alone

# The bundled chat page is same-origin and needs no CORS. List other frontends
# in ALLOWED_ORIGINS (comma-separated).
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        o.strip() for o in
        os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if o.strip()
    ],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


class DefaultHeaders:
    """Plain ASGI, because @app.middleware would put a queue between each streamed token and the student."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                # Without this, browsers may keep running an old app.js after a deploy
                headers.setdefault("Cache-Control", "no-cache")
            await send(message)

        await self.app(scope, receive, send_with_headers)


app.add_middleware(DefaultHeaders)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    """FastAPI's default handler repeats the bad input, which fails if that isn't valid JSON (NaN, broken Unicode)."""
    return JSONResponse(
        {"detail": [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in error.errors()]}, status_code=422)


# ---- Request / Response schemas -------------------------------------------

class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description="The question to ask about the Anna University IT department",
        examples=["What courses does the IT department offer?"],
    )
    history: list[Turn] = Field(
        default=[], max_length=6,
        description="Most recent turns, oldest first, so follow-up questions make sense",
    )


class QueryResponse(BaseModel):
    answer: str = Field(description="The generated answer; [n] cites the n-th source")
    sources: list[str] = Field(description="Source URLs the answer was grounded in")
    used_search: bool = Field(description="True if the answer came from live web search fallback")
    cache_hit: bool = Field(
        default=False,
        description="True if this answer was served from the semantic cache "
                     "without calling the LLM (or the RAG pipeline) at all",
    )
    from_knowledge_base: bool = Field(
        default=False, description="True if the answer is grounded in department pages or documents")
    response_time_seconds: float = Field(description="Time taken to process this request")


class HealthResponse(BaseModel):
    status: str
    service: str


class StatusResponse(BaseModel):
    ready: bool = Field(description="True once the knowledge base has content and an LLM key is set")
    llm_configured: bool
    knowledge_chunks: int
    refreshing: bool
    last_refreshed: float | None = Field(description="Unix time of the last successful scrape")
    cache: str = Field(description='"redis", "memory" or "off"')


class FeedbackRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    answer: str = Field(default="", max_length=8000)
    helpful: bool


# ---- Helpers ---------------------------------------------------------------

def require_admin(authorization: str = Header(default="")) -> None:
    token = os.getenv("ADMIN_TOKEN", "")
    if not token:
        raise HTTPException(status_code=404)  # admin API is off unless configured
    if not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
        raise HTTPException(status_code=401, detail="Invalid admin token")


def _record(kind: str, question: str, answer: str = "") -> None:
    try:
        feedback.record(kind, question, answer)
    except (sqlite3.Error, OSError) as e:
        logger.warning(f"Could not record {kind}: {e}")


def _finish(question: str, result: dict, start_time: float) -> QueryResponse:
    """Shared end of a query: log it, note KB gaps, build the public response."""
    elapsed = time.time() - start_time
    cache_hit = result.get("cache_hit", False)
    logger.info(f"Query processed in {elapsed:.2f}s (cache_hit={cache_hit}, used_search={result['used_search']})")
    if result["used_search"] and not cache_hit and not result.get("error"):
        _record("unanswered" if result.get("not_found") else "web", question)

    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        used_search=result["used_search"],
        cache_hit=cache_hit,
        from_knowledge_base=bool(result["sources"]) and not result["used_search"],
        response_time_seconds=round(elapsed, 2),
    )


# ---- Routes -------------------------------------------------------------

@app.head("/health", include_in_schema=False)
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Basic liveness check — useful for uptime monitoring or load balancers."""
    return {"status": "ok", "service": "au-it-rag-api"}


@app.get("/status", response_model=StatusResponse)
def status():
    """What the service can do right now."""
    chunks, kb = vectorstore.count(), knowledge.status()
    llm_configured = bool(os.getenv("GROQ_API_KEY"))
    return {
        "ready": chunks > 0 and llm_configured,
        "llm_configured": llm_configured,
        "knowledge_chunks": chunks,
        "refreshing": kb["refreshing"],
        "last_refreshed": kb["last_refreshed"],
        "cache": semantic_cache.backend(),
    }


@app.post(
    "/query", response_model=QueryResponse, dependencies=[Depends(rate_limit.check)],
    responses={503: {"description": "The LLM is busy or down; Retry-After says when to try again, if known"}},
)
async def query_endpoint(request: QueryRequest):
    """
    Ask a question. The agent retrieves from the knowledge base first,
    and automatically falls back to live web search if the knowledge
    base doesn't have enough context to answer confidently.
    """
    start_time = time.time()
    history = [t.model_dump() for t in request.history]

    try:
        result = await anyio.to_thread.run_sync(
            lambda: router.route_and_answer(request.question, history=history), limiter=_question_threads)

    except ConfigurationError as e:
        # Server misconfiguration (e.g. missing API key) — this is a 500,
        # not something the client did wrong.
        logger.error(f"Configuration error: {e}")
        raise HTTPException(status_code=500, detail=CONFIG_ERROR)

    except Exception as e:
        # Catch-all safety net: never let a raw exception/stack trace leak
        # to the client. Log the real error for debugging, return a clean
        # generic message instead.
        logger.error(f"Unexpected error processing query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=UNEXPECTED_ERROR)

    if result.get("error"):
        wait = result.get("retry_after")
        raise HTTPException(
            status_code=503, detail=result["answer"],
            headers={"Retry-After": str(math.ceil(wait))} if wait else None)

    return _finish(request.question, result, start_time)


@app.post("/query/stream", dependencies=[Depends(rate_limit.check)])
async def query_stream(request: QueryRequest):
    """
    Same as /query, but streamed as server-sent events. Each `data:` line is a
    JSON object whose `type` is status, token, reset (discard tokens so far),
    done (the full /query response) or error.
    """
    def events():
        start_time = time.time()
        answer = router.stream_and_answer(request.question, history=[t.model_dump() for t in request.history])
        try:
            for event in answer:
                if event["type"] == "done":
                    if event["result"].get("error"):
                        event = {"type": "error", "text": event["result"]["answer"]}
                    else:
                        response = _finish(request.question, event["result"], start_time)
                        event = {"type": "done", **response.model_dump()}
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            is_config = isinstance(e, ConfigurationError)
            logger.error(f"Streaming query failed: {e}", exc_info=not is_config)
            message = CONFIG_ERROR if is_config else UNEXPECTED_ERROR
            yield f"data: {json.dumps({'type': 'error', 'text': message})}\n\n"
        finally:
            answer.close()

    async def stream():
        source = events()
        try:
            while (event := await anyio.to_thread.run_sync(next, source, None, limiter=_question_threads)) is not None:
                yield event
        finally:
            source.close()  # the student left: stop the LLM call instead of paying for the rest

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        # Tell proxies to pass events on immediately instead of buffering
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/feedback", status_code=204, dependencies=[Depends(rate_limit.check_feedback)])
def submit_feedback(request: FeedbackRequest):
    """Rate an answer."""
    _record("up" if request.helpful else "down", request.question, request.answer)


@app.get("/admin/feedback", dependencies=[Depends(require_admin)])
def admin_feedback():
    """Ratings, plus the questions the knowledge base couldn't answer."""
    return feedback.summary()


@app.post("/admin/refresh", status_code=202, dependencies=[Depends(require_admin)])
def admin_refresh():
    """
    Re-scrape and re-index now. Takes about a minute, so it runs in the
    background: /status shows `refreshing`, then a new `last_refreshed`.
    """
    if knowledge.status()["refreshing"]:
        raise HTTPException(status_code=409, detail="A refresh is already running")
    threading.Thread(target=knowledge.refresh, name="kb-refresh-now", daemon=True).start()
    return {"status": "started"}


# ---- Static content ----------------------------------------------------------

@app.head("/", include_in_schema=False)
@app.get("/", include_in_schema=False)
def chat_page():
    return FileResponse(
        os.path.join(STATIC_DIR, "index.html"),
        headers={
            "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'self'",
        },
    )


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/documents", StaticFiles(directory=DOCUMENTS_DIR, check_dir=False), name="documents")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
