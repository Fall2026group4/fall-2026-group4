"""CPU unit tests of the generation loop and metrics with a fake model (no checkpoints needed)."""
import threading
from types import SimpleNamespace

import pytest
import torch

from splice_lab.backend import generation as g
from splice_lab.backend import live as lv

V, EOS = 10, 9


class FakeAdapter:
    """Deterministic toy model: next token = (last token + shift) % 9, shift 1 for the original, 2 for 'relu';
    emits EOS once the sequence reaches ``eos_at`` tokens (prompt included)."""

    def __init__(self, eos_at=None):
        self.eos, self.eos_at, self.device = EOS, eos_at, 'cpu'
        self.m = SimpleNamespace(label='Fake')
        self.calls = []

    def decode(self, ids):
        return ''.join(chr(97 + i) for i in ids if i != EOS)

    def sae_fns(self):
        return {'relu': 2}

    def new_cache(self):
        return {'seq': []}

    def forward(self, new_ids, cache, fn, prefill):
        self.calls.append((prefill, len(new_ids)))
        cache['seq'] += new_ids
        nxt = EOS if self.eos_at and len(cache['seq']) >= self.eos_at else (cache['seq'][-1] + (fn or 1)) % 9
        lp = torch.full((V,), -20.0)
        lp[nxt] = -0.01
        return lp.log_softmax(-1)


def plan(n=3, budget=5, requested=None):
    return g.Plan('gpt2', list(range(n)), requested or budget, budget)


def test_greedy_streams_budget_and_free_running_metrics():
    ev = list(g.run(FakeAdapter(), plan(), threading.Lock()))
    assert [e[0] for e in ev] == ['start'] + ['step'] * 5 + ['done']
    s = {x.name: x for x in ev[-1][1]['streams']}
    assert s['original'].ids == [3, 4, 5, 6, 7] and s['relu'].ids == [4, 6, 8, 1, 3]
    assert all(x.stop == 'length' for x in s.values())
    fr = g.free_running(list(s.values()))
    assert fr['relu']['identical_prefix'] == 0 and fr['original']['identical_all']


def test_eos_stops_a_stream_and_is_not_fed_back():
    ad = FakeAdapter(eos_at=5)
    ev = list(g.run(ad, plan(budget=8), threading.Lock()))
    s = {x.name: x for x in ev[-1][1]['streams']}
    assert s['original'].ids[-1] == EOS and s['original'].stop == 'eos' and len(s['original'].ids) == 3
    assert sum(1 for p, n in ad.calls if not p) == sum(len(x.ids) - 1 for x in s.values())


def test_context_cut_is_reported():
    ev = list(g.run(FakeAdapter(), plan(budget=2, requested=64), threading.Lock()))
    assert ev[0][1]['context_cut'] and all(x.stop == 'context_limit' for x in ev[-1][1]['streams'])


def test_deltas_rebuild_the_text():
    ev = list(g.run(FakeAdapter(), plan(), threading.Lock()))
    text = ''
    for kind, d in ev:
        if kind == 'step' and 'relu' in d['deltas']:
            x = d['deltas']['relu']
            text = text[:x['at']] + x['text']
    assert text == {x.name: x for x in ev[-1][1]['streams']}['relu'].text


def test_repeated_ngram_rate():
    assert g.repeated_ngram_rate([1, 2, 3]) is None
    assert g.repeated_ngram_rate([1, 2, 3, 4, 5]) == 0
    assert g.repeated_ngram_rate([1, 2, 3, 4] * 3) == pytest.approx(5 / 9)


def test_prepare_validates_length_and_room():
    m = SimpleNamespace(label='GPT-2 Small', tokenize=lambda t: [0] + [1] * len(t.split()))
    with pytest.raises(lv.InputError):
        g.prepare(m, 'gpt2', 'a b', 100)
    with pytest.raises(lv.InputError):
        g.prepare(m, 'gpt2', ' '.join(['a'] * 127), 64)
    p = g.prepare(m, 'gpt2', ' '.join(['a'] * 100), 64)
    assert p.budget == 27 and p.context_cut


# ----------------------------------------------------------------------------------------------------- API
def _client(monkeypatch, verified=True, status='ready'):
    from fastapi.testclient import TestClient
    from splice_lab.backend import server

    m = SimpleNamespace(label='GPT-2 Small', tokenize=lambda t: [0] + [1] * len(t.split()))
    monkeypatch.setattr(server, 'GEN_VERIFIED', (verified, 'test'))
    monkeypatch.setattr(server.LIVE, 'status', {'gpt2': status, 'gemma': 'loading'})
    monkeypatch.setattr(server.LIVE, 'models', {'gpt2': m})
    monkeypatch.setattr(server, 'ADAPTERS', {'gpt2': FakeAdapter()})
    monkeypatch.setattr(g, 'summary', lambda ad, plan, done, lock: {'streams': {s.name: {'text': s.text} for s in done['streams']}})
    return TestClient(server.app)


def _events(body):
    import json
    out = []
    for block in body.strip().split('\n\n'):
        lines = dict(line.split(': ', 1) for line in block.split('\n'))
        out.append((lines['event'], json.loads(lines['data'])))
    return out


def test_generate_streams_server_sent_events(monkeypatch):
    c = _client(monkeypatch)
    r = c.post('/api/generate', json={'model': 'gpt2', 'text': 'a b c', 'max_new': 64})
    assert r.status_code == 200 and r.headers['content-type'].startswith('text/event-stream')
    ev = _events(r.text)
    assert ev[0][0] == 'start' and ev[0][1]['budget'] == 64 and ev[-1][0] == 'done'
    assert sum(k == 'step' for k, _ in ev) == 64
    assert set(ev[-1][1]['streams']) == {'original', 'relu'}


def test_generate_refuses_before_streaming(monkeypatch):
    c = _client(monkeypatch)
    assert c.post('/api/generate', json={'model': 'gpt2', 'text': 'a', 'max_new': 100}).status_code == 422
    assert c.post('/api/generate', json={'model': 'gpt2', 'text': ' '.join(['a'] * 127)}).status_code == 422
    assert c.post('/api/generate', json={'model': 'gpt2', 'text': 'a', 'decoding': {'method': 'sample', 'top_p': 0}}).status_code == 422
    assert c.post('/api/generate', json={'model': 'gpt2', 'text': 'a', 'decoding': {'method': 'beam'}}).status_code == 422
    assert c.post('/api/generate', json={'model': 'gemma', 'text': 'a'}).status_code == 503        # still loading
    c = _client(monkeypatch, verified=False)
    assert c.post('/api/generate', json={'model': 'gpt2', 'text': 'a'}).status_code == 503


def test_generate_public_mode_caps_generations_and_releases_slots(monkeypatch):
    from splice_lab.backend import public
    c = _client(monkeypatch)
    lim = public.Limiter()
    monkeypatch.setattr(public, 'ENABLED', True)
    monkeypatch.setattr(public, 'LIMITER', lim)
    ok = {'model': 'gpt2', 'text': 'a b c', 'max_new': 64}
    assert c.post('/api/generate', json=ok).status_code == 200 and len(lim.generating) == 0     # slot released at the end
    assert c.post('/api/generate', json={**ok, 'max_new': 100}).status_code == 422 and len(lim.generating) == 0
    for _ in range(public.MAX_GENERATIONS):
        lim.start_generation()
    r = c.post('/api/generate', json=ok)
    assert r.status_code == 429 and 'busy' in r.json()['detail']


def test_generation_verification_report_matches_code():
    import json
    rep = json.loads(g.GEN_REPORT.read_text())
    assert rep['passed'] and rep['gen_code_hash'] == g.gen_code_hash()


# ----------------------------------------------------------------------------------------------------- decoding
CONFIGS = [g.Decoding(), g.Decoding(repetition_penalty=1.2), g.Decoding('sample', temperature=0.7),
           g.Decoding('sample', top_k=40), g.Decoding('sample', top_p=0.9), g.Decoding('sample', temperature=0.7, top_p=0.9),
           g.Decoding('sample', temperature=0.7, top_p=0.9, repetition_penalty=1.2)]


def _hf_processed(logits, history, d):
    from transformers import (LogitsProcessorList, RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper,
                              TopKLogitsWarper, TopPLogitsWarper)
    procs = []
    if d.repetition_penalty != 1.0:
        procs.append(RepetitionPenaltyLogitsProcessor(d.repetition_penalty))
    if d.method == 'sample':
        if d.temperature != 1.0:
            procs.append(TemperatureLogitsWarper(d.temperature))
        if d.top_k > 0:
            procs.append(TopKLogitsWarper(d.top_k))
        if d.top_p < 1.0:
            procs.append(TopPLogitsWarper(d.top_p))
    return LogitsProcessorList(procs)(torch.tensor([history]), logits[None].clone())[0]


@pytest.mark.parametrize('d', CONFIGS)
def test_processing_equals_hugging_face(d):
    gen = torch.Generator().manual_seed(1)
    logits = torch.randn(5000, generator=gen) * 4
    history = [0, 17, 17, 300, 4999, 42]
    ours, ref = g.process(logits, history, d), _hf_processed(logits, history, d)
    assert torch.equal(torch.isfinite(ours), torch.isfinite(ref))
    assert (ours.softmax(-1) - ref.softmax(-1)).abs().max() <= 1e-6


def test_sampling_is_seeded_shared_and_reproducible():
    d = g.Decoding('sample', temperature=1.5, seed=7)
    run = lambda d_: {x.name: x.ids for x in list(g.run(FakeAdapter(), g.Plan('gpt2', [0, 1, 2], 20, 20, d_), threading.Lock()))[-1][1]['streams']}  # noqa: E731
    assert run(d) == run(d)
    assert g.uniforms(d, 5) == g.uniforms(d, 5) and g.uniforms(d, 5) != g.uniforms(g.Decoding('sample', seed=8), 5)


def test_sampling_never_picks_a_masked_token():
    logits = torch.tensor([5.0, 4.0, -1.0, 3.0])
    plan = g.Plan('gpt2', [0], 1, 1, g.Decoding('sample', top_k=2))
    for u in (0.0, 1e-12, 0.5, 0.999999, 1.0):
        s = g.Stream('original', None, logits=logits)
        assert g._choose(s, plan, u) in (0, 1)


def test_identical_distributions_give_identical_samples():
    logits = torch.randn(300, generator=torch.Generator().manual_seed(3))
    plan = g.Plan('gpt2', [0], 1, 1, g.Decoding('sample', top_p=0.9, seed=0))
    for u in g.uniforms(g.Decoding('sample', seed=5), 50):
        a, b = g.Stream('original', None, logits=logits), g.Stream('x', None, logits=logits.clone())
        assert g._choose(a, plan, u) == g._choose(b, plan, u)


def test_decoding_validation():
    for bad in (dict(method='beam'), dict(temperature=0), dict(top_p=0), dict(repetition_penalty=0.5), dict(top_k=-1)):
        with pytest.raises(lv.InputError):
            g.Decoding(**bad)
