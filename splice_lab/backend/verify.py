#!/usr/bin/env python3
"""Splice Lab verification gate (plan §9). Writes splice_lab/data/verification_report.json.

Run from the repository root with the isolated venv (GPU, about 15 minutes):
    python -m splice_lab.backend.verify

Only VALIDATION rows are read. The data are the 100 OWT validation sequences used by Phase 0, plus the GoT and RepE
validation texts for tokenisation. No test row is read.

The backend serves live outputs only if every critical gate passes, for exactly the code hash recorded here.
Tolerances (PROGRESS.md, "Plan inconsistencies" item 1):
* Two independent research evaluations of the same SAEs agree to 2.3e-5 (ΔCE) and 5e-6 (KL), and within one
  prediction in 12,600 (top-1).
* The gates use 1e-4 nats (ΔCE, KL) and 3/12,600 (top-1).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import statistics
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from splice_lab.backend import catalog as cat
from splice_lab.backend.config import BOS_ID, LAYERS, MAX_TOKENS, NOISE_SEED, REPO, VERIFICATION_REPORT, artifact_root
from splice_lab.backend.service import (RequestError, SpliceService, code_hash, fm, prompt_metrics, sha256_file)

TOL_NATS = 1e-4
TOL_TOP1 = 3 / 12600
PHASE0 = 'results/openwebtext/spliced_evaluation/per_run.csv'
ARCHS = ('relu', 'topk', 'jumprelu')


def load_owt_validation(root):
    """Same logic as spliced_reconstruction_evaluation.load_owt_validation, rooted at the artifact checkout."""
    seqs, acts = [], {L: [] for L in LAYERS}
    for p in sorted((root / 'data/activations/gpt2_small/validation').glob('chunk_*.pt')):
        c = torch.load(p, map_location='cpu', weights_only=False)
        for i, n in enumerate(c['lengths']):
            seqs.append(c['tokens'][i, :int(n)].clone())
            for L in LAYERS:
                acts[L].append(c['activations'][f'blocks.{L}.hook_resid_pre'][i, :int(n)].clone())
    return seqs, acts


class Gate:
    def __init__(self, gid, name, critical, reference, tolerance):
        self.d = {'id': gid, 'name': name, 'critical': critical, 'reference': reference, 'tolerance': tolerance,
                  'passed': None, 'details': {}}

    def result(self, passed, **details):
        self.d['passed'] = bool(passed)
        self.d['details'].update(details)
        return self


def aggregate(rows):
    n = sum(r['n_predictions'] for r in rows)
    return {k: sum(r[k] * r['n_predictions'] for r in rows) / n for k in ('delta_ce', 'kl_mean', 'top1_agreement')}


def service_aggregate(svc, seqs, sae_id, n_random=1):
    """The real request path (splice_ids) over every document, aggregated over predictions like owt_eval."""
    sae_rows, rnd = [], []
    for s in seqs:
        r = svc.splice_ids(s, sae_id, 'all_non_bos', n_random=n_random, top_k=1)
        sae_rows.append(r['prompt']['sae'])
        rnd.append((r['prompt']['sae']['n_predictions'], r['prompt']['random']['delta_ce']['values']))
    return aggregate(sae_rows), rnd


def compare(got, ref):
    diffs = {'delta_ce': abs(got['delta_ce'] - ref['delta_ce']), 'kl_mean': abs(got['kl_mean'] - ref['kl_mean'])}
    if ref.get('top1_agreement') is not None and not pd.isna(ref.get('top1_agreement')):
        diffs['top1_agreement'] = abs(got['top1_agreement'] - ref['top1_agreement'])
    ok = diffs['delta_ce'] <= TOL_NATS and diffs['kl_mean'] <= TOL_NATS and diffs.get('top1_agreement', 0) <= TOL_TOP1
    return ok, diffs


def reference_values(entry):
    """Behavioural reference for a catalog entry, read from the committed result file."""
    L, m, a, s = entry['layer'], entry['method'], entry['architecture'], entry['seed']
    if m == 'base':
        p = pd.read_csv(REPO / PHASE0)
        r = p[(p.layer == L) & (p.architecture == a) & (p.seed == s) & (p.intervention == 'sae_reconstruction')]
        assert len(r) == 1
        r = r.iloc[0]
        return {'delta_ce': r.owt__delta_ce, 'kl_mean': r.owt__kl_mean, 'top1_agreement': r.owt__top1_agreement,
                'source': PHASE0, 'sha256': r.checkpoint_sha256}
    if m in ('scaled', 'kl_finetune', 'mse_control'):
        f = entry['reference']
        d = pd.read_csv(REPO / f)
        fam = {'scaled': 'r2', 'kl_finetune': 'r4_kl', 'mse_control': 'r4_mse'}[m]
        r = d[(d.family == fam) & (d.name == a) & (d.seed == s)]
        assert len(r) == 1, (entry['sae_id'], len(r))
        r = r.iloc[0]
        return {'delta_ce': r.splice_delta_ce, 'kl_mean': r.splice_kl_mean, 'top1_agreement': r.splice_top1_agreement,
                'source': f, 'sha256': r.checkpoint_sha256}
    f = entry['reference']
    d = pd.read_csv(REPO / f)
    arm = {'output_kl': 'kl'}.get(m, m)
    r = d[(d.layer == L) & (d.arm == arm) & (d.architecture == a) & (d.seed == s)]
    assert len(r) == 1, (entry['sae_id'], len(r))
    r = r.iloc[0]
    return {'delta_ce': r.splice_owt_delta_ce, 'kl_mean': r.splice_owt_kl, 'top1_agreement': None, 'source': f,
            'sha256': r.checkpoint_sha256}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(VERIFICATION_REPORT))
    args = ap.parse_args()
    t_start = time.time()
    root = artifact_root()
    gates = []
    entries = cat.load()['entries']

    # ---------------------------------------------------------------- G1 environment
    g = Gate('G1', 'Environment pin', True, 'results/shared/spliced_evaluation/run_info.json', 'exact')
    run_info = json.loads((REPO / 'results/shared/spliced_evaluation/run_info.json').read_text())
    env = {'torch': torch.__version__, 'transformer_lens': metadata.version('transformer-lens'),
           'gpu': torch.cuda.get_device_name(0), 'fastapi': metadata.version('fastapi')}
    t0 = time.time()
    svc = SpliceService()
    cold_model_s = time.time() - t0
    env['gpt2_snapshot'] = svc.provenance['model_snapshot']
    gates.append(g.result(env['torch'] == run_info['torch'] and env['gpu'] == run_info['gpu']
                          and env['gpt2_snapshot'] == '607a30d783dfa663caf39e06633721c8d4cfcd7e'
                          and svc.provenance['research_splice_script_sha256'] == run_info['script_sha256'],
                          environment=env, phase0_torch=run_info['torch'], phase0_gpu=run_info['gpu'],
                          research_script_sha256_matches_phase0=svc.provenance['research_splice_script_sha256']
                          == run_info['script_sha256']))
    print('G1', gates[-1].d['passed'], flush=True)

    seqs, cached = load_owt_validation(root)
    assert len(seqs) == 100 and all(len(s) == 128 for s in seqs)

    # ---------------------------------------------------------------- G2 tokenisation
    g = Gate('G2', 'Tokenisation (BOS + GPT-2 BPE, no truncation)', True,
             'HookedTransformer.to_tokens(prepend_bos=True) as in Phase 0; independent GPT2TokenizerFast', 'exact')
    from transformers import GPT2TokenizerFast
    tk = GPT2TokenizerFast.from_pretrained('gpt2')
    texts = []
    for name in ('cities', 'neg_cities'):
        df = pd.read_csv(REPO / f'data/got/{name}.csv')
        sp_ = pd.read_csv(REPO / f'data/got/splits/{name}_splits.csv').set_index('row_id')
        df['split'] = sp_.loc[np.arange(len(df)), 'split'].to_numpy()
        texts += df[df.split == 'val'].statement.tolist()
    rp = pd.read_csv(REPO / 'data/repe/persona_pairs.csv')
    texts += rp[rp.split == 'validation'].prompt.tolist()
    bad = 0
    for t in texts:
        a = svc.tokenize(t).tolist()
        if a != [BOS_ID] + tk.encode(t) or a != svc.model.to_tokens(t, prepend_bos=True)[0].tolist():
            bad += 1
    # OWT: cached ids are what the SAEs saw; the service must accept them unchanged and start with BOS
    owt_ok = all(int(s[0]) == BOS_ID for s in seqs)
    gates.append(g.result(bad == 0 and owt_ok, n_texts=len(texts), mismatches=bad, owt_bos_first=owt_ok))
    print('G2', gates[-1].d['passed'], flush=True)

    # ---------------------------------------------------------------- G3 checkpoint identity
    g = Gate('G3', 'Checkpoint identity (SHA-256 vs registry; config vs catalog)', True,
             'docs/checkpoint_registry.csv', 'exact')
    reg = pd.read_csv(REPO / 'docs/checkpoint_registry.csv').set_index('path')
    bad = []
    for e in entries:
        digest = sha256_file(root / e['path'])
        ck = torch.load(root / e['path'], map_location='cpu', weights_only=False)
        cfg = ck.get('config') or {}
        arch = cfg.get('architecture') or (cfg.get('original_config') or {}).get('architecture')
        d_sae = ck['model_state_dict']['encoder.weight'].shape[0]
        if digest != e['sha256'] or digest != reg.loc[e['path'], 'sha256'] or arch != e['architecture'] \
                or d_sae != e['d_sae']:
            bad.append(e['sae_id'])
    gates.append(g.result(not bad, n_checkpoints=len(entries), failures=bad))
    print('G3', gates[-1].d['passed'], flush=True)

    # ---------------------------------------------------------------- G4 catalog validity
    g = Gate('G4', 'Only OWT-L0-matched, creditable checkpoints served', True,
             'per_run.csv matched_10pct; tables/t_impl_summary.tex (L0 guard)', 'exact')
    p0 = pd.read_csv(REPO / PHASE0)
    base_ok = all(bool(p0[(p0.layer == e['layer']) & (p0.architecture == e['architecture']) & (p0.seed == e['seed'])]
                       .matched_10pct.iloc[0]) for e in entries if e['method'] == 'base')
    ids = {e['sae_id'] for e in entries}
    excluded = not any(f'L8/output_kl/{a}/s{s}' in ids for a in ('relu', 'jumprelu') for s in (42, 1042, 2042))
    gates.append(g.result(base_ok and excluded, base_matched=base_ok, not_creditable_excluded=excluded))
    print('G4', gates[-1].d['passed'], flush=True)

    # ---------------------------------------------------------------- G5 activation site
    g = Gate('G5', 'Intervention site: captured blocks.L.hook_resid_pre equals the cached SAE training activations',
             True, 'data/activations/gpt2_small/validation (fp16 cache)', 'relative max |diff| <= 1e-2 (Phase-0 rule)')
    worst = {}
    for L in LAYERS:
        rel = 0.0
        for i in range(0, 100, 10):
            x = svc.sp.resid(seqs[i][None], L)[0].cpu()
            assert x.shape == (128, 768)
            c = cached[L][i].float()
            rel = max(rel, float((x - c).abs().max() / c.abs().max()))
        worst[L] = rel
    gates.append(g.result(all(v <= 1e-2 for v in worst.values()), rel_max_abs_diff=worst, shape=[128, 768]))
    print('G5', gates[-1].d['passed'], worst, flush=True)

    # ---------------------------------------------------------------- G6 identity, G7 determinism
    g6 = Gate('G6', 'Identity intervention changes nothing', True, 'Phase-0 identity rows; M6 gate',
              'max |dlogp| <= 1e-5 and KL <= 1e-7')
    g7 = Gate('G7', 'Determinism: repeated passes identical', True, 'Phase-0 determinism check', '<= 1e-5')
    worst_id, worst_kl, worst_det = 0.0, 0.0, 0.0
    for L in LAYERS:
        sid = f'L{L}/base/topk/s42'
        for i in range(0, 100, 20):
            r1 = svc.splice_ids(seqs[i], sid, n_random=2, top_k=5)
            r2 = svc.splice_ids(seqs[i], sid, n_random=2, top_k=5)
            worst_id = max(worst_id, r1['controls']['identity_max_abs_logprob_diff'])
            worst_kl = max(worst_kl, abs(r1['prompt']['identity']['kl_mean']), abs(r1['final']['kl_identity']))
            for k in ('delta_ce', 'kl_mean'):
                worst_det = max(worst_det, abs(r1['prompt']['sae'][k] - r2['prompt']['sae'][k]),
                                abs(r1['prompt']['random'][k]['mean'] - r2['prompt']['random'][k]['mean']))
    gates.append(g6.result(worst_id <= 1e-5 and worst_kl <= 1e-7, max_abs_logprob_diff=worst_id, max_kl=worst_kl))
    gates.append(g7.result(worst_det <= 1e-5, max_abs_metric_diff=worst_det))
    print('G6/G7', worst_id, worst_kl, worst_det, flush=True)

    # ---------------------------------------------------------------- G8 metrics vs owt_eval
    g = Gate('G8', 'Metric formulas: service prompt_metrics == research owt_eval; normalised distributions', True,
             'scripts/shared/spliced_reconstruction_evaluation.py:owt_eval', '<= 1e-6')
    rs, sp = svc.rs, svc.sp
    worst = 0.0
    norm_err = 0.0
    for L in LAYERS:
        sae = svc.sae(f'L{L}/base/relu/s1042')
        for i in (3, 47, 91):
            s = seqs[i]
            toks, lens = rs.pad([s], BOS_ID)
            lp_o = sp.logprobs(toks, lens)
            ref = rs.owt_eval(sp, [s], L, rs.sae_fn(sae), [lp_o])
            lp_s = sp.logprobs(toks, lens, L, rs.sae_fn(sae), 'all')
            (mine,), _, _ = prompt_metrics(lp_o, lp_s, toks, lens)
            worst = max(worst, *(abs(mine[k] - ref[k]) for k in ('delta_ce', 'kl_mean', 'top1_agreement')))
            norm_err = max(norm_err, float((lp_s.exp().sum(-1) - 1).abs().max()))
    gates.append(g.result(worst <= 1e-6 and norm_err <= 1e-4, max_abs_diff_vs_owt_eval=worst,
                          max_prob_sum_error=norm_err, vocab=int(lp_s.shape[-1])))
    print('G8', worst, norm_err, flush=True)

    # ---------------------------------------------------------------- G9 base reproduction, G12 other families
    g9 = Gate('G9', 'Reproduce Phase-0 behaviour for all 36 base SAEs (service request path, 100 OWT val docs)', True,
              PHASE0, f'|ΔΔCE|,|ΔKL| <= {TOL_NATS}; |Δtop1| <= {TOL_TOP1:.2e}')
    g12 = Gate('G12', 'Reproduce R2 / R4 / IMP-L behaviour for every other served checkpoint', True,
               'ladder_layer{L}_r2_resjb.csv; r4 ladder; multilayer_finetune/per_sae_layer{L}.csv',
               f'|ΔΔCE|,|ΔKL| <= {TOL_NATS}; |Δtop1| <= {TOL_TOP1:.2e} where recorded')
    rows9, rows12 = [], []
    t0 = time.time()
    for e in entries:
        ref = reference_values(e)
        got, _ = service_aggregate(svc, seqs, e['sae_id'])
        ok, diffs = compare(got, ref)
        row = {'sae_id': e['sae_id'], 'passed': ok, 'sha256_matches_reference_run': ref['sha256'] == e['sha256'],
               **{f'service_{k}': v for k, v in got.items()},
               **{f'reference_{k}': (None if pd.isna(ref[k]) else float(ref[k]))
                  for k in ('delta_ce', 'kl_mean', 'top1_agreement') if ref[k] is not None},
               **{f'absdiff_{k}': v for k, v in diffs.items()}, 'reference_file': ref['source']}
        (rows9 if e['method'] == 'base' else rows12).append(row)
        if not ok or not row['sha256_matches_reference_run']:
            print('  MISMATCH', row, flush=True)
    for gg, rows in ((g9, rows9), (g12, rows12)):
        df = pd.DataFrame(rows)
        gates.append(gg.result(bool(df.passed.all() and df.sha256_matches_reference_run.all()), n=len(df),
                               max_absdiff_delta_ce=float(df.absdiff_delta_ce.max()),
                               max_absdiff_kl=float(df.absdiff_kl_mean.max()),
                               max_absdiff_top1=float(df.absdiff_top1_agreement.max())
                               if 'absdiff_top1_agreement' in df else None, rows=rows))
        print(gg.d['id'], gg.d['passed'], gg.d['details']['max_absdiff_delta_ce'], gg.d['details']['max_absdiff_kl'],
              flush=True)
    print(f'  G9/G12 {time.time() - t0:.0f}s', flush=True)

    # ---------------------------------------------------------------- G10 random control, Phase-0 seeding
    g = Gate('G10', 'Norm-matched random-error control reproduces Phase 0 exactly (same seed and batch order)', True,
             PHASE0 + ' (norm_matched_random_error rows)', f'|ΔΔCE|,|ΔKL| <= {TOL_NATS}')
    p_rand = p0[p0.intervention == 'norm_matched_random_error']
    owt_orig = rs.owt_original(sp, seqs)
    rows = []
    for e in [e for e in entries if e['method'] == 'base']:
        L, a, s = e['layer'], e['architecture'], e['seed']
        sae = svc.sae(e['sae_id'])
        gen = torch.Generator(device='cuda').manual_seed(NOISE_SEED + 1000 * L + s + ARCHS.index(a))
        got = rs.owt_eval(sp, seqs, L, rs.noise_like_error(sae, gen), owt_orig)
        ref = p_rand[(p_rand.layer == L) & (p_rand.architecture == a) & (p_rand.seed == s)].iloc[0]
        ok, diffs = compare(got, {'delta_ce': ref.owt__delta_ce, 'kl_mean': ref.owt__kl_mean,
                                  'top1_agreement': ref.owt__top1_agreement})
        rows.append({'sae_id': e['sae_id'], 'passed': ok, 'service': got['delta_ce'], 'reference': ref.owt__delta_ce,
                     **diffs})
    df = pd.DataFrame(rows)
    gates.append(g.result(bool(df.passed.all()), n=len(df), max_absdiff_delta_ce=float(df.delta_ce.max()),
                          max_absdiff_kl=float(df.kl_mean.max()), rows=rows))
    print('G10', gates[-1].d['passed'], df.delta_ce.max(), flush=True)

    # ---------------------------------------------------------------- G11 multi-draw random control
    g = Gate('G11', 'Live multi-draw random control is consistent with the research single-draw aggregate', True,
             PHASE0 + ' and r2_scaled_saes/ladder/ladder_layer{L}_old.csv (two independent single draws)',
             '|research - mean of 8 draw-aggregates| <= 3 sd(draw-aggregates) + 1e-4')
    rows = []
    for L in LAYERS:
        for a in ARCHS:
            sid = f'L{L}/base/{a}/s42'
            _, rnd = service_aggregate(svc, seqs, sid, n_random=8)
            n = np.array([x[0] for x in rnd])
            vals = np.array([x[1] for x in rnd])                     # [docs, 8]
            per_draw = (vals * n[:, None]).sum(0) / n.sum()          # 8 full-set aggregates, one per draw index
            mu, sd = float(per_draw.mean()), float(per_draw.std(ddof=1))
            refs = [float(p_rand[(p_rand.layer == L) & (p_rand.architecture == a) & (p_rand.seed == 42)]
                          .owt__delta_ce.iloc[0])]
            lad = REPO / f'results/openwebtext/r2_scaled_saes/ladder/ladder_layer{L}_old.csv'
            if lad.is_file():
                ld = pd.read_csv(lad)
                refs.append(float(ld[(ld.name == a) & (ld.seed == 42)].splice_noise_delta_ce.iloc[0]))
            ok = all(abs(r - mu) <= 3 * sd + 1e-4 for r in refs)
            rows.append({'sae_id': sid, 'passed': ok, 'draw_aggregate_mean': mu, 'draw_aggregate_sd': sd,
                         'draw_aggregate_cv': sd / mu if mu else None, 'research_single_draws': refs})
    df = pd.DataFrame(rows)
    gates.append(g.result(bool(df.passed.all()), rows=rows))
    print('G11', gates[-1].d['passed'], flush=True)

    # ---------------------------------------------------------------- G13 reconstruction metrics and L0
    g = Gate('G13', 'Reconstruction metrics (EV, L0) on OWT validation match the research values', True,
             PHASE0 + ' owt_val_recon__* (computed from the fp16 cache)',
             '|ΔEV| <= 2e-3 and |ΔL0|/L0 <= 1 % (fresh fp32 activations vs fp16 cache)')
    rows = []
    for e in [e for e in entries if e['method'] == 'base']:
        L = e['layer']
        sae = svc.sae(e['sae_id'])
        xs = torch.cat([svc.sp.resid(seqs[i][None], L)[0, 1:] for i in range(100)])
        x_hat, z, _ = sae(xs)
        m = fm.reconstruction_metrics(xs.double().cpu(), x_hat.double().cpu(), (z > 0).sum(-1).cpu())
        ref = p0[(p0.layer == L) & (p0.architecture == e['architecture']) & (p0.seed == e['seed'])
                 & (p0.intervention == 'sae_reconstruction')].iloc[0]
        dev_ev = abs(m['explained_variance'] - ref.owt_val_recon__explained_variance)
        dev_l0 = abs(m['l0'] - ref.owt_val_recon__l0) / ref.owt_val_recon__l0
        rows.append({'sae_id': e['sae_id'], 'passed': dev_ev <= 2e-3 and dev_l0 <= 0.01, 'ev': m['explained_variance'],
                     'ref_ev': ref.owt_val_recon__explained_variance, 'l0': m['l0'], 'ref_l0': ref.owt_val_recon__l0,
                     'absdiff_ev': dev_ev, 'reldiff_l0': dev_l0})
    df = pd.DataFrame(rows)
    gates.append(g.result(bool(df.passed.all()), max_absdiff_ev=float(df.absdiff_ev.max()),
                          max_reldiff_l0=float(df.reldiff_l0.max()), rows=rows))
    print('G13', gates[-1].d['passed'], df.absdiff_ev.max(), df.reldiff_l0.max(), flush=True)

    # ---------------------------------------------------------------- G14 latency, memory, robustness
    g = Gate('G14', 'Latency, memory stability and input validation', True, 'plan §9',
             'warm p95 < 500 ms (n_random 8); GPU memory growth < 50 MB over 200 requests; model load < 60 s; '
             'malformed inputs rejected')
    prompt = 'The Eiffel Tower is located in the city of'
    presets = [f'L{L}/base/topk/s42' for L in LAYERS] + ['L8/scaled/topk/s42', 'L11/kl_finetune/topk/s42',
                                                         'L3/method_a/topk/s42']
    for sid in presets:
        svc.splice(prompt, sid)
    torch.cuda.synchronize()
    gc.collect()
    mem0 = torch.cuda.memory_allocated()
    lat = []
    for k in range(200):
        t = time.time()
        svc.splice(prompt if k % 2 else ' '.join(['word'] * 120), presets[k % len(presets)], n_random=8)
        lat.append(1000 * (time.time() - t))
    torch.cuda.synchronize()
    gc.collect()
    growth_mb = (torch.cuda.memory_allocated() - mem0) / 2 ** 20
    rejected = 0
    for bad in [('', 'L8/base/topk/s42'), ('x ' * 200, 'L8/base/topk/s42'), ('Hello world', 'L5/base/topk/s42'),
                ('Hi', 'L8/base/topk/s42')]:
        try:
            svc.splice(*bad)
        except RequestError:
            rejected += 1
    p50, p95 = float(np.percentile(lat, 50)), float(np.percentile(lat, 95))
    gates.append(g.result(p95 < 500 and growth_mb < 50 and cold_model_s < 60 and rejected == 4,
                          latency_ms_p50=p50, latency_ms_p95=p95, latency_ms_max=float(max(lat)),
                          gpu_memory_growth_mb=growth_mb, gpu_peak_allocated_mb=torch.cuda.max_memory_allocated() / 2**20,
                          host_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                          model_load_s=cold_model_s, malformed_rejected=f'{rejected}/4', n_requests=200))
    print('G14', gates[-1].d['details'], flush=True)

    # ---------------------------------------------------------------- G17 context guard
    g = Gate('G17', 'Context guard: no prompt longer than the SAE training context; no silent truncation', True,
             'manuscript §5.1 (128-token SAEs fail at long context)', 'exact')
    ok127 = ok128 = False
    ids = seqs[0]
    try:
        svc.splice_ids(ids, 'L1/base/relu/s42', n_random=1)
        ok127 = True
    except RequestError:
        pass
    try:
        svc.splice_ids(torch.cat([ids, ids[1:2]]), 'L1/base/relu/s42', n_random=1)
    except RequestError:
        ok128 = True
    gates.append(g.result(ok127 and ok128, accepts_127_text_tokens=ok127, rejects_128_text_tokens=ok128,
                          max_tokens_including_bos=MAX_TOKENS))
    print('G17', gates[-1].d['passed'], flush=True)

    # ---------------------------------------------------------------- report
    critical_ok = all(x.d['passed'] for x in gates if x.d['critical'])
    report = {
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'code_hash': code_hash(), 'provenance': svc.provenance, 'artifact_root_name': root.name,
        'data': 'OWT validation (100 x 128 tokens, Phase-0 cache); GoT cities/neg_cities and RepE validation texts. '
                'No test row read.',
        'tolerances': {'nats': TOL_NATS, 'top1': TOL_TOP1,
                       'basis': 'two independent research evaluations of the same SAEs agree to 2.3e-5 (dCE), 5e-6 '
                                '(KL); see splice_lab/PROGRESS.md'},
        'all_critical_passed': critical_ok, 'runtime_s': round(time.time() - t_start, 1),
        'gates': [x.d for x in gates],
    }
    out = Path(args.out)
    out.write_text(json.dumps(report, indent=1, default=float) + '\n')
    print(f'\nall critical passed: {critical_ok}  ({report["runtime_s"]} s) -> {out}')
    for x in gates:
        print(f"  {x.d['id']:>4} {'PASS' if x.d['passed'] else 'FAIL'}  {x.d['name']}")
    return 0 if critical_ok else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception:                      # noqa: BLE001
        traceback.print_exc()
        sys.exit(2)
