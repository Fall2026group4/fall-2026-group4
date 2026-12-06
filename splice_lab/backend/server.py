"""Playground API (FastAPI) on 127.0.0.1:8000; the Vite site proxies /api to it.

    GET  /api/health    model status (loading / ready / error), token limits, held-out reference numbers
    POST /api/predict   {"model": "gpt2" | "gemma", "text": "..."} -> live prediction per SAE (ReLU, TopK, JumpReLU)

Both models load once in a background thread at start-up (GPT-2 first) and stay resident, so the port opens at once.
/api/predict answers 503 unless data/live_verification.json passed for exactly the running code (live_code_hash).
Every answer is computed for the submitted text; precomputed results are never substituted.
"""
from __future__ import annotations

import json
import logging
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from splice_lab.backend import live as lv

log = logging.getLogger('splice_lab')
LIVE = lv.Live()
DATA = lv.REPO / 'splice_lab/data'


def verification():
    try:
        rep = json.loads(lv.LIVE_REPORT.read_text())
    except FileNotFoundError:
        return False, 'no live_verification.json'
    if rep.get('live_code_hash') != lv.live_code_hash():
        return False, 'live_verification.json was produced for different code'
    return bool(rep.get('passed')), rep.get('generated_utc')


VERIFIED = verification()


LABELS = {'gpt2': 'GPT-2 Small', 'gemma': 'Gemma-2-2B'}
LIMITS = {'gpt2': lv.GPT2Live.max_tokens, 'gemma': lv.GemmaLive.max_tokens}
PUBLIC = ('available', 'width', 'layer', 'heldout', 'reason')


def saes(key):
    """Per-architecture public info (no paths or hashes) once the model has loaded."""
    m = LIVE.models.get(key)
    return None if m is None else [{'arch': a, **{k: v for k, v in m.info[a].items() if k in PUBLIC}} for a in lv.ARCHS]


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=LIVE.load, name='model-load', daemon=True).start()
    yield


app = FastAPI(title='SAE Faithfulness playground', version='2.0', lifespan=lifespan)


class PredictRequest(BaseModel):
    model: Literal['gpt2', 'gemma']
    text: str = Field(max_length=lv.MAX_CHARS + 1000)


@app.get('/api/health')
def health():
    return {'verified': VERIFIED[0], 'max_chars': lv.MAX_CHARS,
            'models': {k: {'label': LABELS[k], 'max_tokens': LIMITS[k], 'status': LIVE.status[k], 'saes': saes(k)} for k in LABELS}}


@app.post('/api/predict')
def predict(req: PredictRequest):
    if not VERIFIED[0]:
        raise HTTPException(503, f'live inference is not verified for this code ({VERIFIED[1]})')
    status = LIVE.status[req.model]
    if status == 'loading':
        raise HTTPException(503, f'{LABELS[req.model]} is still loading')
    if status != 'ready':
        log.error('%s failed to load: %s', req.model, LIVE.errors.get(req.model))
        raise HTTPException(503, f'{LABELS[req.model]} is unavailable')
    try:
        r = LIVE.predict(req.model, req.text)
    except lv.InputError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception:                                              # noqa: BLE001
        log.exception('inference failed')
        raise HTTPException(500, 'inference failed; please try again') from None
    r['original_top'].pop('token_id', None)
    for s_ in r['saes']:
        for t in s_.get('top', []):
            t.pop('token_id', None)
    return r
