"""FastAPI server for the Splice Lab.

Start from the repository root, with the isolated venv:
    SPLICE_LAB_ARTIFACT_ROOT=<checkout with checkpoints> python -m uvicorn splice_lab.backend.server:app --port 8000

Endpoints:
* ``GET /v1/health``: model, provenance and verification status.
* ``GET /v1/catalog``: served checkpoints and method descriptions.
* ``POST /v1/next-token``: one live splice computation.

``/v1/next-token`` answers 503 unless ``splice_lab/data/verification_report.json`` passed all critical gates for exactly
the code that is running (``service.code_hash``). Unverified scientific output is never served.
"""
from __future__ import annotations

import logging
import threading
import traceback
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# The service module (torch, TransformerLens, GPT-2, checkpoints) is imported lazily, in a background thread at
# startup, so the port opens at once and /v1/health can answer "starting" instead of refusing connections for the
# ~25 s cold import + model load. The computation itself (service.py, hashed for verification) is unchanged.
log = logging.getLogger('splice_lab')
STATE = {'service': None, 'error': None}


def _load_service():
    try:
        from splice_lab.backend.service import SpliceService
        STATE['service'] = SpliceService()
    except Exception as exc:          # noqa: BLE001
        STATE['error'] = f'{type(exc).__name__}: {exc}'
        log.error('service failed to start: %s', STATE['error'])


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_load_service, name='splice-service-load', daemon=True).start()
    yield


app = FastAPI(title='SAE Faithfulness Splice Lab', version='1.0', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origin_regex=r'http://(localhost|127\.0\.0\.1)(:\d+)?',
                   allow_methods=['GET', 'POST'], allow_headers=['Content-Type'])


class SpliceRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    sae_id: str = Field(min_length=1, max_length=64)
    positions: Literal['all_non_bos', 'final'] = 'all_non_bos'
    n_random: int = Field(default=8, ge=1, le=16)
    top_k: int = Field(default=10, ge=1, le=20)


def _service():
    svc = STATE['service']
    if svc is None:
        raise HTTPException(503, detail=f'model not loaded: {STATE["error"] or "starting"}')
    return svc


@app.get('/v1/health')
def health():
    svc = STATE['service']
    if svc is None:
        return {'status': 'error' if STATE['error'] else 'starting', 'error': STATE['error'], 'verified': False}
    from splice_lab.backend.service import verification_status
    verified, info = verification_status(svc.code_hash)
    return {'status': 'ok', 'verified': verified, 'verification': info, 'model': svc.provenance['model'],
            'provenance': svc.provenance, 'catalog_size': len(svc.catalog), 'model_load_seconds': svc.load_seconds}


@app.get('/v1/catalog')
def catalog():
    return _service().catalog_doc


@app.post('/v1/next-token')
def next_token(req: SpliceRequest):
    svc = _service()
    from splice_lab.backend.service import RequestError, verification_status
    verified, info = verification_status(svc.code_hash)
    if not verified:
        raise HTTPException(503, detail=f'backend not verified: {info.get("reason")}')
    try:
        out = svc.splice(req.text, req.sae_id, req.positions, req.n_random, req.top_k)
    except RequestError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    except Exception as exc:          # noqa: BLE001
        log.error('splice failed: %s', traceback.format_exc())
        raise HTTPException(500, detail=f'{type(exc).__name__}: {exc}') from exc
    out['verification'] = info
    return out
