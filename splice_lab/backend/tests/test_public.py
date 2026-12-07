"""Public mode (backend/public.py): rate limits, generation cap, security headers, site serving. CPU only."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from splice_lab.backend import public


def test_limiter_per_visitor_windows():
    lim = public.Limiter()
    n = public.LIMITS['/api/generate'][0][0]
    for i in range(n):
        assert lim.check('a', '/api/generate', now=100.0 + i) == 0
    assert lim.check('a', '/api/generate', now=110.0) > 0          # per-minute window full
    assert lim.check('b', '/api/generate', now=110.0) == 0         # other visitors unaffected
    assert lim.check('a', '/api/predict', now=110.0) == 0          # other endpoint unaffected
    assert lim.check('a', '/api/generate', now=161.0) == 0         # window has moved on


def test_limiter_global_cap(monkeypatch):
    monkeypatch.setattr(public, 'GLOBAL_PER_MINUTE', 3)
    lim = public.Limiter()
    for v in 'abc':
        assert lim.check(v, '/api/predict', now=1.0) == 0
    assert lim.check('d', '/api/predict', now=2.0) > 0


def test_generation_slots_release_and_expire():
    lim = public.Limiter()
    assert all(lim.start_generation(now=0.0) for _ in range(public.MAX_GENERATIONS))
    assert not lim.start_generation(now=1.0)
    lim.end_generation()
    assert lim.start_generation(now=2.0)
    assert not lim.start_generation(now=3.0)
    assert lim.start_generation(now=public.GENERATION_TTL + 1.0)  # a slot never released is reclaimed


def test_visitor_uses_last_forwarded_entry():
    class R:
        headers = {'x-forwarded-for': '6.6.6.6, 203.0.113.7'}
        client = None
    assert public.visitor(R) == '203.0.113.7'


def test_visitor_header_trusted_only_when_configured(monkeypatch):
    class R:
        headers = {'x-forwarded-for': '10.0.0.9', 'x-splice-visitor': '198.51.100.4'}
        client = None
    monkeypatch.setattr(public, 'VISITOR_HEADER', None)              # default: the header is ignored
    assert public.visitor(R) == '10.0.0.9'
    monkeypatch.setattr(public, 'VISITOR_HEADER', 'x-splice-visitor')  # behind the authenticated Modal proxy
    assert public.visitor(R) == '198.51.100.4'

    class NoHeader:
        headers = {'x-forwarded-for': '10.0.0.9'}
        client = None
    assert public.visitor(NoHeader) == '10.0.0.9'


@pytest.fixture
def site(tmp_path, monkeypatch):
    (tmp_path / 'index.html').write_text('<!doctype html><title>site</title>')
    monkeypatch.setattr(public, 'DIST', tmp_path)
    monkeypatch.setattr(public, 'LIMITER', public.Limiter())
    monkeypatch.setattr(public, 'LIMITS', {'/api/predict': ((2, 60),), '/api/generate': ((1, 60),)})
    app = FastAPI()

    @app.post('/api/predict')
    def predict():
        return {'ok': True}

    @app.get('/api/health')
    def health():
        return {'ok': True}

    public.install(app)
    return TestClient(app)


def test_site_served_with_security_headers(site):
    r = site.get('/')
    assert r.status_code == 200 and 'site' in r.text
    assert r.headers['x-frame-options'] == 'DENY' and "default-src 'self'" in r.headers['content-security-policy']
    assert site.get('/api/health').json() == {'ok': True}


def test_rate_limit_answers_429_per_visitor(site):
    h = {'X-Forwarded-For': '198.51.100.1'}
    assert site.post('/api/predict', headers=h).status_code == 200
    assert site.post('/api/predict', headers=h).status_code == 200
    r = site.post('/api/predict', headers=h)
    assert r.status_code == 429 and int(r.headers['retry-after']) > 0 and 'wait' in r.json()['detail']
    assert site.post('/api/predict', headers={'X-Forwarded-For': '198.51.100.2'}).status_code == 200
    assert all(site.get('/api/health').status_code == 200 for _ in range(10))   # health is not limited


def test_install_refuses_without_built_site(tmp_path, monkeypatch):
    monkeypatch.setattr(public, 'DIST', tmp_path)
    with pytest.raises(RuntimeError, match='npm run build'):
        public.install(FastAPI())
