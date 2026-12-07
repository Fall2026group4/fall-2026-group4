"""Playground API (FastAPI) on 127.0.0.1:8000; the Vite site proxies /api to it.

    GET  /api/health    model status (loading / ready / error), token limits, held-out reference numbers
    POST /api/predict   {"model": "gpt2" | "gemma", "text": "..."} -> live prediction per SAE (ReLU, TopK, JumpReLU)
    POST /api/generate  {"model", "text", "max_new": 64 | 128 | 256, "decoding": {...}} -> server-sent events: start, step (one per
                        position, text deltas per stream), done (texts, free-running and teacher-forced metrics), error

Both models load once in a background thread at start-up (GPT-2 first) and stay resident, so the port opens at once.
/api/predict answers 503 unless data/live_verification.json passed for exactly the running code (live_code_hash);
/api/generate likewise needs data/generation_verification.json for gen_code_hash (gates G1-G8).
Every answer is computed for the submitted text; precomputed results are never substituted.
SPLICE_LAB_PUBLIC=1 (backend/public.py): also serves the built site, with rate limits and security headers.
"""
from __future__ import annotations

import json
import logging
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from splice_lab.backend import generation as gen
from splice_lab.backend import live as lv
from splice_lab.backend import public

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


def generation_verification():
    """Both reports must have passed for the running code: G1-G8 (generation) and R0-R5 (decoding)."""
    h = gen.gen_code_hash()
    for path in (gen.GEN_REPORT, gen.DEC_REPORT):
        try:
            rep = json.loads(path.read_text())
        except FileNotFoundError:
            return False, f'no {path.name}'
        if rep.get('gen_code_hash') != h:
            return False, f'{path.name} was produced for different code'
        if not rep.get('passed'):
            return False, f'{path.name} did not pass'
    return True, rep.get('generated_utc')


def presets():
    """Decoding presets offered by the page: greedy, plus the default chosen by the decoding study (data file)."""
    try:
        return json.loads(gen.PRESETS_FILE.read_text())['presets']
    except FileNotFoundError:
        return {'greedy': gen.GREEDY.as_dict()}


GEN_VERIFIED = generation_verification()
ADAPTERS: dict = {}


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


app = FastAPI(title='SAE Faithfulness playground', version='2.0', lifespan=lifespan,
              **({'docs_url': None, 'redoc_url': None, 'openapi_url': None} if public.ENABLED else {}))


class PredictRequest(BaseModel):
    model: Literal['gpt2', 'gemma']
    text: str = Field(max_length=lv.MAX_CHARS + 1000)


class DecodingRequest(BaseModel):
    method: Literal['greedy', 'sample'] = 'greedy'
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int = 0


class GenerateRequest(PredictRequest):
    max_new: Literal[64, 128, 256] = 128
    decoding: DecodingRequest = Field(default_factory=DecodingRequest)


def require_ready(model, verified):
    if not verified[0]:
        raise HTTPException(503, f'live inference is not verified for this code ({verified[1]})')
    status = LIVE.status[model]
    if status == 'loading':
        raise HTTPException(503, f'{LABELS[model]} is still loading')
    if status != 'ready':
        log.error('%s failed to load: %s', model, LIVE.errors.get(model))
        raise HTTPException(503, f'{LABELS[model]} is unavailable')


@app.get('/api/health')
def health():
    return {'verified': VERIFIED[0], 'max_chars': lv.MAX_CHARS,
            'generation': {'verified': GEN_VERIFIED[0], 'lengths': list(gen.LENGTHS), 'limits': gen.LIMIT,
                           'presets': presets()},
            'models': {k: {'label': LABELS[k], 'max_tokens': LIMITS[k], 'status': LIVE.status[k], 'saes': saes(k)} for k in LABELS}}


@app.post('/api/predict')
def predict(req: PredictRequest):
    require_ready(req.model, VERIFIED)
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


def sse(kind, data):
    return f'event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'


@app.post('/api/generate')
def generate(req: GenerateRequest):
    """Paragraph generation (greedy or sampled, identical for every stream), streamed. Input errors are answered before the stream starts (422)."""
    require_ready(req.model, GEN_VERIFIED)
    m = LIVE.models[req.model]
    try:
        plan = gen.prepare(m, req.model, req.text, req.max_new, gen.Decoding(**req.decoding.model_dump()))
    except lv.InputError as exc:
        raise HTTPException(422, str(exc)) from exc
    ad = ADAPTERS.get(req.model) or ADAPTERS.setdefault(req.model, gen.ADAPTERS[req.model](m))
    if public.ENABLED and not public.LIMITER.start_generation():
        return public.busy()

    def events():
        try:
            for kind, data in gen.run(ad, plan, LIVE.lock):
                if kind == 'done':
                    yield sse('done', gen.summary(ad, plan, data, LIVE.lock))
                else:
                    yield sse(kind, data)
        except Exception:                                          # noqa: BLE001
            log.exception('generation failed')
            yield sse('error', {'message': 'generation failed; please try again'})
        finally:
            if public.ENABLED:
                public.LIMITER.end_generation()

    return StreamingResponse(events(), media_type='text/event-stream',
                             headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


if public.ENABLED:                                                   # last: the site is mounted after every /api route
    public.install(app)
