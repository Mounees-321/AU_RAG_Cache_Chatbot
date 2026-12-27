"""
rate_limit.py — Protects the free LLM quota from loops and abuse.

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

# Generous per client: a whole hostel or lab can share one campus IP address
PER_CLIENT = int(os.getenv("RATE_LIMIT_PER_CLIENT", "20"))
TOTAL = int(os.getenv("RATE_LIMIT_TOTAL", "60"))
WINDOW_SECONDS = 60

_hits: dict[str, deque] = {}
_lock = threading.Lock()


def _client(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return forwarded or (request.client.host if request.client else "unknown")


def check(request: Request) -> None:
    """FastAPI dependency: raises 429 when over a limit."""
    now = time.monotonic()
    client = f"client:{_client(request)}"
    with _lock:
        for key in list(_hits):
            while _hits[key] and _hits[key][0] <= now - WINDOW_SECONDS:
                _hits[key].popleft()
            if not _hits[key]:
                del _hits[key]
        for key, limit in ((client, PER_CLIENT), ("total", TOTAL)):
            hits = _hits.get(key, ())
            if len(hits) >= limit:
                wait = math.ceil(hits[0] + WINDOW_SECONDS - now)
                raise HTTPException(
                    status_code=429,
                    detail=f"Too many questions right now. Please try again in {wait} seconds.",
                    headers={"Retry-After": str(wait)},
                )
        for key in (client, "total"):
            _hits.setdefault(key, deque()).append(now)
