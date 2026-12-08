"""Public mode (SPLICE_LAB_PUBLIC=1): what the API needs when it is reachable from the internet through a tunnel.

* serves the built site (frontend/dist) from the same origin, so a single local port is published;
* per-visitor rate limits on /api/predict and /api/generate, plus a cap on generations in flight (GPU time is shared);
* security headers on every response; the interactive API docs are switched off.

The server still binds 127.0.0.1 only; the tunnel (Tailscale Funnel) is the sole way in. The visitor is identified by the
last X-Forwarded-For entry, i.e. the one appended by the local proxy (an entry the visitor sent cannot be the last one).
Limits are in-memory, per process, and reset on restart. Without SPLICE_LAB_PUBLIC the API behaves exactly as before.
"""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

ENABLED = os.environ.get('SPLICE_LAB_PUBLIC') == '1'
DIST = Path(__file__).resolve().parents[1] / 'frontend/dist'

# (requests, seconds) windows per visitor; every window must have room. Overridable for tests.
LIMITS = {
    '/api/predict': ((20, 60), (300, 3600)),
    '/api/generate': ((4, 60), (40, 3600)),
}
SCALE = float(os.environ.get('SPLICE_LAB_RATE_SCALE', '1'))      # >1 only for the browser test suite, never in service
LIMITS = {p: tuple((int(n * SCALE), s) for n, s in w) for p, w in LIMITS.items()}
MAX_GENERATIONS = 2                    # streams running or waiting for the GPU lock, all visitors together (the page
                                       # gives up after 30 s without an event, so the queue is kept short)
GENERATION_TTL = 600                   # a slot is reclaimed after this many seconds even if a stream never ended
GLOBAL_PER_MINUTE = int(120 * SCALE)   # all visitors together, both endpoints

HEADERS = {
    'X-Content-Type-Options': 'nosniff',
    'Referrer-Policy': 'no-referrer',
    'X-Frame-Options': 'DENY',
    'Permissions-Policy': 'camera=(), microphone=(), geolocation=()',
    'Content-Security-Policy': "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                               "font-src 'self' data:; img-src 'self' data:; connect-src 'self'; object-src 'none'; "
                               "base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
}


# Behind the authenticated Modal proxy (deploy/modal), every request reaches this app from the proxy, so X-Forwarded-For
# names the proxy, not the visitor. The proxy then sends the visitor in this header. It is trusted only because the GPU
# app refuses any request without the proxy's shared secret. Unset everywhere else.
VISITOR_HEADER = os.environ.get('SPLICE_LAB_VISITOR_HEADER')


def visitor(request):
    if VISITOR_HEADER and request.headers.get(VISITOR_HEADER):
        return request.headers[VISITOR_HEADER]
    xff = request.headers.get('x-forwarded-for')
    if xff:
        return xff.split(',')[-1].strip()
    return request.client.host if request.client else 'unknown'


class Limiter:
    def __init__(self):
        self.lock = threading.Lock()
        self.hits: dict = defaultdict(deque)          # (key, path) -> timestamps
        self.generating: deque = deque()              # start times of generations in flight

    def _room(self, key, windows, now):
        q = self.hits[key]
        longest = max(s for _, s in windows)
        while q and q[0] <= now - longest:
            q.popleft()
        for n, s in windows:
            if sum(1 for t in q if t > now - s) >= n:
                return int(s - (now - next(t for t in q if t > now - s))) + 1
        return 0

    def check(self, who, path, now=None):
        """Seconds to wait (0 = allowed, and the request is counted)."""
        now = time.monotonic() if now is None else now
        with self.lock:
            wait = max(self._room((who, path), LIMITS[path], now), self._room(('*', '*'), ((GLOBAL_PER_MINUTE, 60),), now))
            if wait:
                return wait
            self.hits[(who, path)].append(now)
            self.hits[('*', '*')].append(now)
            return 0

    def start_generation(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            while self.generating and self.generating[0] <= now - GENERATION_TTL:
                self.generating.popleft()
            if len(self.generating) >= MAX_GENERATIONS:
                return False
            self.generating.append(now)
            return True

    def end_generation(self):
        with self.lock:
            if self.generating:
                self.generating.popleft()


LIMITER = Limiter()


class PublicMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        path = request.url.path
        if request.method == 'POST' and path in LIMITS:
            wait = LIMITER.check(visitor(request), path)
            if wait:
                return JSONResponse({'detail': f'Too many requests; please wait {wait} s and try again.'},
                                    status_code=429, headers={'Retry-After': str(wait), **HEADERS})
        response = await call_next(request)
        response.headers.update(HEADERS)
        return response


def busy():
    return JSONResponse({'detail': 'The demo is busy with other visitors’ paragraphs; please try again in a minute.'},
                        status_code=429, headers={'Retry-After': '30'})


def install(app):
    """Wire public mode into the app (called after every API route is registered)."""
    from fastapi.staticfiles import StaticFiles
    app.add_middleware(PublicMiddleware)
    if not (DIST / 'index.html').exists():
        raise RuntimeError(f'public mode needs the built site: run `npm run build` in splice_lab/frontend ({DIST} missing)')
    app.mount('/', StaticFiles(directory=DIST, html=True), name='site')
