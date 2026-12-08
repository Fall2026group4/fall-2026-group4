"""Public deployment of the SAE Faithfulness demo (Splice Lab) on Modal.

Two functions in one app:

* ``web``: a small CPU container that serves the built site (``splice_lab/frontend/dist``, unchanged) with the same
  security headers as public mode, and forwards ``/api/*`` to ``gpu``. A plain page fetch, such as a crawler's,
  never wakes the GPU; the browser's health poll does, which warms the models while the visitor reads the page.
* ``gpu``: the unchanged FastAPI backend (``splice_lab.backend.server:app``) in public mode on one A10G. Two locks:
  * Modal's edge requires a workspace proxy token, so unauthenticated requests never start a GPU container;
  * the app also requires the proxy's shared secret. The backend's
  per-visitor rate limits key on ``X-Splice-Visitor``, which only the proxy sets.

Cost controls:
* at most one GPU container, and none while idle (it stops 5 min after the last request);
* per-request timeouts;
* the backend's rate limits and generation cap;
* a request-body limit at the proxy;
* the Modal workspace budget ($30/month; set in the dashboard, Usage & Billing).

(No `from __future__ import annotations`: FastAPI must resolve the `Request` annotations of the routes defined inside
``web``.)

Deploy from the repository root:  ~/sae-project/modal-venv/bin/modal deploy splice_lab/deploy/modal/modal_app.py
"""
import os
from pathlib import Path

import modal

APP_NAME = 'sae-faithfulness-demo'
HERE = Path(__file__).resolve().parent
# splice_lab/deploy/modal -> repository root. Only meaningful where the app is deployed from: inside a container this
# file is /root/modal_app.py and the image (with its local files) is already built, so the paths below are not read.
REPO = HERE.parents[2] if modal.is_local() else Path('/')
APP_DIR = '/root/app'
SECRET_NAME = 'sae-faithfulness-demo-proxy'             # PROXY_SECRET (random; created by deploy.sh)
PROXY_HEADER = 'x-splice-proxy'
VISITOR_HEADER = 'x-splice-visitor'
MAX_BODY = 32 * 1024                                     # the largest valid request is ~5 KB (4,000-character prompt)

app = modal.App(APP_NAME)
assets = modal.Volume.from_name('sae-faithfulness-demo-assets')
proxy_secret = modal.Secret.from_name(SECRET_NAME)
edge_secret = modal.Secret.from_name('sae-faithfulness-demo-edge')   # MODAL_KEY / MODAL_SECRET (workspace proxy token)
health_cache = modal.Dict.from_name('sae-faithfulness-demo-health', create_if_missing=True)

# Exactly the research files the backend reads (code-hash inputs and reference tables); nothing else from the repository.
RESEARCH_FILES = [
    'src/__init__.py', 'src/evaluation/__init__.py', 'src/evaluation/faithfulness_metrics.py',
    'src/evaluation/pile_splicing.py', 'src/sae/__init__.py', 'src/sae/checkpoint_registry.py', 'src/sae/modern_sae.py',
    'scripts/shared/spliced_reconstruction_evaluation.py', 'scripts/openwebtext/03_training_sae.py',
    'results/gemma2_pile/gemma_scope_splicing/preregistration.json',
    'results/gemma2_pile/gemma_scope_splicing/gates.json',
    'results/gemma2_pile/gemma_scope_splicing/summary_by_layer.csv',
    'results/openwebtext/spliced_evaluation/per_run.csv',
]
SPLICE_LAB_IGNORE = ['**/__pycache__/**', '**/*.pyc', '.env', 'logs/**', 'pdf/**', 'screenshots/**', 'backend/tests/**',
                     'frontend/node_modules/**', 'frontend/src/**', 'frontend/public/**', 'frontend/test-results/**',
                     'frontend/playwright-report/**', 'deploy/modal/__pycache__/**']

gpu_image = (
    modal.Image.debian_slim(python_version='3.14')
    .pip_install_from_requirements(str(HERE / 'requirements-gpu.txt'))
    .env({'PYTHONPATH': APP_DIR, 'HF_HOME': '/assets/hf', 'HF_HUB_CACHE': '/assets/hf/hub', 'HF_HUB_OFFLINE': '1',
          'TRANSFORMERS_OFFLINE': '1', 'SPLICE_LAB_ARTIFACT_ROOT': '/assets/artifacts', 'SPLICE_LAB_PUBLIC': '1',
          'SPLICE_LAB_VISITOR_HEADER': VISITOR_HEADER, 'TOKENIZERS_PARALLELISM': 'false'})
    .add_local_dir(REPO / 'splice_lab', f'{APP_DIR}/splice_lab', ignore=SPLICE_LAB_IGNORE, copy=False)
)
for rel in RESEARCH_FILES:
    gpu_image = gpu_image.add_local_file(REPO / rel, f'{APP_DIR}/{rel}', copy=False)

web_image = (
    modal.Image.debian_slim(python_version='3.13')
    .pip_install('fastapi==0.165.2', 'starlette==1.10.0', 'httpx==0.28.1')
    .add_local_dir(REPO / 'splice_lab/frontend/dist', '/root/dist', copy=False)
    .add_local_file(REPO / 'splice_lab/backend/public.py', '/root/public_headers.py', copy=False)
)


@app.function(image=gpu_image, gpu='A10G', cpu=2.0, memory=12288, volumes={'/assets': assets}, secrets=[proxy_secret],
              min_containers=0, max_containers=1, scaledown_window=300, timeout=900)
@modal.concurrent(max_inputs=16)
@modal.asgi_app(label='sae-faithfulness-gpu', requires_proxy_auth=True)   # Modal's edge refuses requests without the
#                     workspace proxy token, before any container starts, so the GPU URL cannot be used to wake the GPU
def gpu():
    import hmac
    import sys

    sys.path.insert(0, APP_DIR)
    os.chdir(APP_DIR)
    from starlette.responses import JSONResponse

    from splice_lab.backend.server import app as api

    secret = os.environ['PROXY_SECRET']

    @api.middleware('http')
    async def only_from_proxy(request, call_next):
        if not hmac.compare_digest(request.headers.get(PROXY_HEADER, ''), secret):
            return JSONResponse({'detail': 'Not found'}, status_code=404)
        return await call_next(request)

    return api


@app.function(image=web_image, cpu=0.25, memory=512, secrets=[proxy_secret, edge_secret], min_containers=0, max_containers=2,
              scaledown_window=120, timeout=900)
@modal.concurrent(max_inputs=200)
@modal.asgi_app(label='sae-faithfulness-demo')
def web():
    import importlib.util

    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.background import BackgroundTask

    spec = importlib.util.spec_from_file_location('public_headers', '/root/public_headers.py')
    ph = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ph)
    HEADERS = ph.HEADERS                                     # the exact security headers of public mode

    gpu_url = modal.Function.from_name(APP_NAME, 'gpu').get_web_url()
    client = httpx.AsyncClient(base_url=gpu_url, headers={PROXY_HEADER: os.environ['PROXY_SECRET'],
                                                           'Modal-Key': os.environ['MODAL_KEY'],
                                                           'Modal-Secret': os.environ['MODAL_SECRET']},
                               timeout=httpx.Timeout(connect=20, read=120, write=30, pool=30), follow_redirects=False)
    site = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def visitor(request: Request) -> str:
        xff = request.headers.get('x-forwarded-for')        # the last entry is the one Modal's edge appended
        if xff:
            return xff.split(',')[-1].strip()
        return request.client.host if request.client else 'unknown'

    def upstream_headers(request: Request) -> dict:
        h = {VISITOR_HEADER: visitor(request)}
        if 'content-type' in request.headers:
            h['content-type'] = request.headers['content-type']
        return h

    def passthrough(r: httpx.Response) -> dict:
        return {k: v for k, v in r.headers.items() if k.lower() in ('retry-after', 'cache-control')}

    async def body(request: Request):
        data = b''
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_BODY:
                return None
        return data

    def unavailable(msg='The inference server is starting or unavailable; please try again shortly.'):
        return JSONResponse({'detail': msg}, status_code=503, headers={'Retry-After': '10', **HEADERS})

    @site.get('/api/health')
    async def health():
        try:
            r = await client.get('/api/health', timeout=httpx.Timeout(8.0, connect=8.0))
        except httpx.HTTPError:
            # GPU container cold-starting: answer with the last real health document, every model marked 'loading'
            # (true: the models load as soon as the container is up). The page keeps polling until they are ready.
            cached = await health_cache.get.aio('health', None)
            if not cached:
                return unavailable()
            for m in cached['models'].values():
                m['status'] = 'loading'
            return JSONResponse(cached, headers={'Cache-Control': 'no-store', **HEADERS})
        if r.status_code == 200:
            doc = r.json()
            if all(m['status'] == 'ready' for m in doc['models'].values()):
                await health_cache.put.aio('health', doc)
        return Response(r.content, status_code=r.status_code, media_type='application/json',
                        headers={**passthrough(r), 'Cache-Control': 'no-store', **HEADERS})

    @site.post('/api/predict')
    async def predict(request: Request):
        data = await body(request)
        if data is None:
            return JSONResponse({'detail': 'Request too large.'}, status_code=413, headers=HEADERS)
        try:
            r = await client.post('/api/predict', content=data, headers=upstream_headers(request),
                                  timeout=httpx.Timeout(70.0, connect=20.0))
        except httpx.HTTPError:
            return unavailable()
        return Response(r.content, status_code=r.status_code, media_type='application/json',
                        headers={**passthrough(r), **HEADERS})

    @site.post('/api/generate')
    async def generate(request: Request):
        data = await body(request)
        if data is None:
            return JSONResponse({'detail': 'Request too large.'}, status_code=413, headers=HEADERS)
        req = client.build_request('POST', '/api/generate', content=data, headers=upstream_headers(request),
                                   timeout=httpx.Timeout(600.0, connect=20.0, read=120.0))
        try:
            r = await client.send(req, stream=True)
        except httpx.HTTPError:
            return unavailable()
        if r.status_code != 200 or not r.headers.get('content-type', '').startswith('text/event-stream'):
            content = await r.aread()
            await r.aclose()
            return Response(content, status_code=r.status_code, media_type=r.headers.get('content-type'),
                            headers={**passthrough(r), **HEADERS})
        return StreamingResponse(r.aiter_raw(), media_type=r.headers['content-type'], background=BackgroundTask(r.aclose),
                                 headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no', **HEADERS})

    @site.api_route('/api/{rest:path}', methods=['GET', 'POST', 'PUT', 'DELETE', 'PATCH'])
    async def no_route(rest: str):
        return JSONResponse({'detail': 'Not found'}, status_code=404, headers=HEADERS)

    @site.get('/robots.txt')
    async def robots():
        return PlainTextResponse('User-agent: *\nDisallow: /api/\n', headers=HEADERS)

    @site.middleware('http')
    async def security_headers(request, call_next):
        response = await call_next(request)
        for k, v in HEADERS.items():
            response.headers.setdefault(k, v)
        return response

    site.mount('/', StaticFiles(directory='/root/dist', html=True), name='site')
    return site
