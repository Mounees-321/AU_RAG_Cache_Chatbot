"""
rate_limit.py — Stops floods and runaway scripts.

Two sliding one-minute windows: per client, and for the whole app. The client
address behind a proxy comes from X-Forwarded-For, which a determined caller
can forge; the app-wide limit still holds then. State is in process memory, so
run a single worker.
"""

import math
import os
import threading
import time
from collections import deque

from fastapi import HTTPException, Request

# Generous per client: a whole class or hostel can share one campus IP address.
# Lower limits wouldn't save LLM quota. Groq's own limit is far below these, and
# generator.py stops calling it as soon as that is reached.
PER_CLIENT = int(os.getenv("RATE_LIMIT_PER_CLIENT", "120"))
TOTAL = int(os.getenv("RATE_LIMIT_TOTAL", "300"))
WINDOW_SECONDS = 60

_hits: dict[str, deque] = {}
_lock = threading.Lock()


def _client(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return forwarded or (request.client.host if request.client else "unknown")


def _limiter(name: str):
    """A FastAPI dependency that raises 429 when over a limit. Each name is counted separately."""

    async def check(request: Request) -> None:
        now = time.monotonic()
        client, total = f"{name}:client:{_client(request)}", f"{name}:total"
        with _lock:
            for key in list(_hits):
                while _hits[key] and _hits[key][0] <= now - WINDOW_SECONDS:
                    _hits[key].popleft()
                if not _hits[key]:
                    del _hits[key]
            for key, limit in ((client, PER_CLIENT), (total, TOTAL)):
                hits = _hits.get(key, ())
                if len(hits) >= limit:
                    wait = math.ceil(hits[0] + WINDOW_SECONDS - now)
                    raise HTTPException(
                        status_code=429,
                        detail=f"Too many questions right now. Please try again in {wait} seconds.",
                        headers={"Retry-After": str(wait)},
                    )
            for key in (client, total):
                _hits.setdefault(key, deque()).append(now)

    return check


check = _limiter("question")
check_feedback = _limiter("feedback")  # rating answers must not use up the questions
