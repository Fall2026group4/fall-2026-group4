"""Unit tests for the Splice Lab backend (CPU only; the GPU gates are in splice_lab/backend/verify.py).

Run from the repository root:  python -m pytest -q splice_lab/backend/tests
"""
import numpy as np
import pytest
import torch

from splice_lab.backend import catalog as cat
from splice_lab.backend.service import code_hash, prompt_metrics


# ----------------------------------------------------------------------------------------------------- catalog
def test_catalog_contents_and_exclusions():
    entries = cat.build()
    ids = {e['sae_id'] for e in entries}
    assert len(entries) == 123
    assert {e['layer'] for e in entries} == {1, 3, 8, 11}
    # base: 4 layers x 3 architectures x 3 seeds
    assert sum(e['method'] == 'base' for e in entries) == 36
    # NOT CREDITABLE output-KL cells (L0 guard failed) are excluded
    assert 'L8/output_kl/relu/s42' not in ids and 'L8/output_kl/jumprelu/s42' not in ids
    assert 'L8/output_kl/topk/s42' in ids and 'L3/output_kl/relu/s42' in ids
    # R2 width ablation / frozen decoder and unsupported layer-method combinations are absent
    assert not any('w3072' in e['path'] or 'frozen_decoder' in e['path'] for e in entries)
    assert not any(e['method'] == 'scaled' and e['layer'] == 3 for e in entries)
    assert not any(e['method'] in ('method_a', 'owt_only', 'output_kl') and e['layer'] in (1, 11) for e in entries)
    for e in entries:
        assert len(e['sha256']) == 64 and not e['path'].startswith('/')


def test_catalog_json_matches_registry():
    assert cat.load()['entries'] == cat.build()


# ----------------------------------------------------------------------------------------------------- metrics
def _numpy_reference(lp_o, lp_x, toks, length):
    """Independent implementation of owt_eval's per-document formulas."""
    lo, lx, t = lp_o[0], lp_x[0], toks[0]
    pos = range(1, length - 1)                      # predictions at 1..len-2 of token t+1
    ce_o = -np.mean([lo[p, t[p + 1]] for p in pos])
    ce_x = -np.mean([lx[p, t[p + 1]] for p in pos])
    kl = np.mean([np.sum(np.exp(lo[p]) * (lo[p] - lx[p])) for p in pos])
    top1 = np.mean([lo[p].argmax() == lx[p].argmax() for p in pos])
    return ce_x - ce_o, kl, top1


@pytest.mark.parametrize('T', [3, 7, 20])
def test_prompt_metrics_match_independent_reference(T):
    g = torch.Generator().manual_seed(T)
    V = 50
    lp_o = torch.randn(1, T, V, generator=g).log_softmax(-1)
    lp_x = (lp_o + 0.5 * torch.randn(1, T, V, generator=g)).log_softmax(-1)
    toks = torch.randint(0, V, (1, T), generator=g)
    (m,), kl_pos, _ = prompt_metrics(lp_o, lp_x, toks, torch.tensor([T]))
    dce, kl, top1 = _numpy_reference(lp_o.double().numpy(), lp_x.double().numpy(), toks.numpy(), T)
    assert m['n_predictions'] == T - 2
    assert m['delta_ce'] == pytest.approx(dce, abs=1e-5)
    assert m['kl_mean'] == pytest.approx(kl, abs=1e-5)
    assert m['top1_agreement'] == pytest.approx(top1)
    assert kl_pos.shape == (1, T - 1) and (kl_pos >= -1e-6).all()


def test_kl_direction_is_original_given_spliced():
    # KL(p||q) for p = original, q = spliced; asymmetric example
    p = torch.tensor([[[0.9, 0.1]] * 3]).log()
    q = torch.tensor([[[0.5, 0.5]] * 3]).log()
    toks = torch.zeros(1, 3, dtype=torch.long)
    (m,), _, _ = prompt_metrics(p, q, toks, torch.tensor([3]))
    kl_pq = 0.9 * np.log(0.9 / 0.5) + 0.1 * np.log(0.1 / 0.5)
    kl_qp = 0.5 * np.log(0.5 / 0.9) + 0.5 * np.log(0.5 / 0.1)
    assert m['kl_mean'] == pytest.approx(kl_pq, abs=1e-6)
    assert abs(kl_pq - kl_qp) > 0.1


def test_identity_gives_zero():
    lp = torch.randn(1, 9, 30).log_softmax(-1)
    toks = torch.randint(0, 30, (1, 9))
    (m,), _, _ = prompt_metrics(lp, lp.clone(), toks, torch.tensor([9]))
    assert m['delta_ce'] == 0 and m['kl_mean'] == 0 and m['top1_agreement'] == 1


def test_batched_rows_are_independent():
    lp_o = torch.randn(1, 6, 20).log_softmax(-1)
    a = (lp_o + torch.randn(1, 6, 20)).log_softmax(-1)
    b = (lp_o + torch.randn(1, 6, 20)).log_softmax(-1)
    toks = torch.randint(0, 20, (1, 6))
    rows, _, _ = prompt_metrics(lp_o, torch.cat([a, b]), toks, torch.tensor([6]))
    (ra,), _, _ = prompt_metrics(lp_o, a, toks, torch.tensor([6]))
    (rb,), _, _ = prompt_metrics(lp_o, b, toks, torch.tensor([6]))
    assert rows[0] == pytest.approx(ra) and rows[1] == pytest.approx(rb)


def test_code_hash_is_stable():
    assert code_hash() == code_hash() and len(code_hash()) == 64


def test_demo_data_provenance():
    """demo_gpt2.json / demo_gemma.json: checkpoint identity, reference numbers and checks equal their sources."""
    import csv
    import json
    from splice_lab.backend.config import REPO
    g = json.loads((REPO / 'splice_lab/data/demo_gpt2.json').read_text())
    entry = next(e for e in json.loads((REPO / 'splice_lab/data/catalog.json').read_text())['entries'] if e['sae_id'] == g['sae']['id'])
    assert g['sae']['sha256'] == entry['sha256'] and g['sae']['checkpoint'] == entry['path']
    rows = [r for r in csv.DictReader(open(REPO / g['reference']['src']))
            if r['checkpoint_sha256'] == entry['sha256'] and r['intervention'] == 'sae_reconstruction']
    assert len(rows) == 1 and float(rows[0]['owt__top1_agreement']) == g['reference']['top1_agreement']
    m = json.loads((REPO / 'splice_lab/data/demo_gemma.json').read_text())
    exp = REPO / 'results/gemma2_pile/gemma_scope_splicing'
    v5 = json.loads((exp / 'gates.json').read_text())['V5']['params_npz_sha256']
    assert m['sae']['params_npz_sha256'] == v5[m['sae']['id']]
    s12 = [r for r in csv.DictReader(open(exp / 'summary_by_layer.csv')) if r['layer'] == '12'][0]
    assert float(s12['top1_agreement_sae']) == m['reference']['top1_agreement']
    gate = m['check']['reproduction_gate']['summary']
    assert all(v['within_margin'] for v in gate.values() if v['required'])
    for d in (g, m):
        assert d['check']['max_abs_prob_diff'] <= d['check']['tolerance_prob'] and len(d['examples']) == 16
        for e in d['examples']:
            assert e['same_top_token'] == (e['without_sae'][0]['token'] == e['with_sae'][0]['token'])
            union = {t['token']: t for t in e['union']}
            for side, key in (('without_sae', 'p_without'), ('with_sae', 'p_with')):
                for t in e[side]:
                    assert union[t['token']][key] == t['p']


def test_live_input_cleaning():
    import pytest
    from splice_lab.backend import live as lv
    assert lv.clean('The cat sat on the   \n') == 'The cat sat on the'
    assert lv.clean('  leading kept') == '  leading kept'
    for bad in ('', '   ', '\n\t', 'a' * (lv.MAX_CHARS + 1), None):
        with pytest.raises(lv.InputError):
            lv.clean(bad)


def test_live_verification_report_matches_code():
    """The committed live verification passed for exactly the current live code (otherwise the API serves 503)."""
    import json
    from splice_lab.backend import live as lv
    rep = json.loads(lv.LIVE_REPORT.read_text())
    assert rep['passed'] and rep['live_code_hash'] == lv.live_code_hash()
    assert all(rep['gates'][g]['pass'] for g in rep['critical_gates'])
    assert rep['gates']['L8 float32 reproduction of the R3 fp32 reference']['max_rel'] <= 1e-3
