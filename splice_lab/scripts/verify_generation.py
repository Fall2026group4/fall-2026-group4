"""Verification gates G1-G8 for paragraph generation (splice_lab/backend/generation.py).

Writes data/generation_verification.json; the API answers /api/generate only if it passed for the current
gen_code_hash(). Plan, prompts and tolerances: splice_lab/PROGRESS.md, "Paragraph generation" (written before the run).
Run from the repository root (CUDA), with the API stopped:
    source splice_lab/.env; export SPLICE_LAB_ARTIFACT_ROOT HF_HUB_OFFLINE=1
    $SPLICE_LAB_VENV/bin/python splice_lab/scripts/verify_generation.py
Refuses to overwrite an existing report (move it aside to re-verify, e.g. after a code change).
"""
from __future__ import annotations

import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from splice_lab.backend import generation as g  # noqa: E402
from splice_lab.backend import live as lv  # noqa: E402

REPO = lv.REPO
_spec = importlib.util.spec_from_file_location('verify_live', Path(__file__).with_name('verify_live.py'))
vl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vl)                                       # hand-written SAEs of the next-token verification

# Fixed before the first run (splice_lab/PROGRESS.md, "Paragraph generation").
PROMPTS = [
    'The cat sat on the',
    'Water freezes at zero degrees',
    'def fibonacci(n):',
    'In conclusion, the results of the experiment suggest that',
    ' '.join(['The committee met again on Tuesday to discuss the budget.'] * 7) + ' After the meeting, the chair said',
    ' '.join(['Researchers in the lab measured the temperature of the samples every hour.'] * 50) + ' The final reading was',
]
REQUESTED = 256                                                    # every stream at the largest budget
TOL = {'gpt2': {'prefill': 1e-5, 'margin': 1e-4, 'chosen': 1e-4, 'tf': 1e-5},
       'gemma': {'prefill': 1e-4, 'margin': 1e-3, 'chosen': 1e-3, 'tf': 1e-4}}
GATES, RESULTS = {}, {}
LOCK = threading.Lock()
RUNS = {'attempted': 0, 'completed': 0, 'errors': []}


def gate(name, ok, **detail):
    GATES[name] = {'pass': bool(ok), **detail}
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {json.dumps(detail, ensure_ascii=False)[:400]}", flush=True)


def identity(v):
    return v.clone()


# ------------------------------------------------------------------ reference: the existing next-token pipeline
def reference_lp(key, m, ids, fn):
    """Log-probs at the last position, computed exactly as live.GPT2Live/GemmaLive.predict (uncached, full sequence)."""
    if key == 'gpt2':
        toks, lens = m.rs.pad([ids], ids[0])
        lp = m.sp.logprobs(toks, lens) if fn is None else m.sp.logprobs(toks, lens, m.layer, fn, 'all')
        return lp[0, -1]
    t = torch.tensor([ids], device=m.device)
    try:
        m.hook.set(fn, m.ps.splice_mask(torch.ones_like(t)) if fn is not None else None)
        return m._run(t)[0, -1].float().log_softmax(-1)
    finally:
        m.hook.set(None)


def reference_generate(key, m, plan, fn, eos):
    """Greedy continuation that recomputes the whole spliced sequence at every step (no KV cache)."""
    ids, toks, chosen, margins = list(plan.ids), [], [], []
    for _ in range(plan.budget):
        lp = reference_lp(key, m, ids, fn)
        v, i = lp.topk(2)
        tok = int(i[0])
        toks.append(tok)
        chosen.append(float(v[0]))
        margins.append(float(v[0] - v[1]))
        if tok == eos:
            break
        ids.append(tok)
    return toks, chosen, margins


def explain_by_feature_set(m, ad, plan, arch, ids_gen, chosen_lp, tol):
    """Deviation 1 (after the first run; splice_lab/PROGRESS.md): for a GPT-2 stream whose chosen-token log-probs differ
    from the uncached reference by more than ``tol`` while every token is identical, record per step whether the SAE's
    active-feature set, as each path actually executes it (one row per cached decode step, all rows in the reference),
    differs at any position. Steps over tolerance must all show such a difference; all other steps must be within tol."""
    sae, fn = m.saes[arch], ad.sae_fns()[arch]
    cap = []

    def spl(start):
        def h(resid, hook):
            xh, z, _ = sae(resid[0, start:].float())
            cap.append(z > 0)
            resid[0, start:] = xh.to(resid.dtype)
            return resid
        return h
    cache = ad.new_cache()
    with torch.inference_mode():
        with m.model.hooks(fwd_hooks=[(ad.hook_name, spl(1))]):
            m.model(torch.tensor([plan.ids], device='cuda'), past_kv_cache=cache)
        for t in ids_gen[:-1]:
            with m.model.hooks(fwd_hooks=[(ad.hook_name, spl(0))]):
                m.model(torch.tensor([[t]], device='cuda'), past_kv_cache=cache)
    a_cached = torch.cat(cap)
    ids, steps = list(plan.ids), []
    for j, tok in enumerate(ids_gen):
        toks, lens = m.rs.pad([ids], ids[0])
        cap.clear()
        with torch.inference_mode(), m.model.hooks(fwd_hooks=[(ad.hook_name, spl(1))]):
            m.model(toks.to('cuda'))
        a_ref = cap[0]
        lp = m.sp.logprobs(toks, lens, m.layer, fn, 'all')[0, -1]
        d = abs(float(lp[tok]) - chosen_lp[j])
        steps.append({'step': j, 'dlogp': d, 'set_differs': not torch.equal(a_ref, a_cached[:len(a_ref)])})
        ids.append(tok)
    over = [s_ for s_ in steps if s_['dlogp'] > tol]
    rest = [s_['dlogp'] for s_ in steps if not s_['set_differs']]
    return {'steps_over_tol': len(over), 'over_tol_with_set_difference': sum(s_['set_differs'] for s_ in over),
            'max_dlogp_without_set_difference': max(rest, default=0.0),
            'explained': all(s_['set_differs'] for s_ in over) and max(rest, default=0.0) <= tol}


def generate(ad, plan, **kw):
    RUNS['attempted'] += 1
    try:
        ev = list(g.run(ad, plan, LOCK, **kw))
    except Exception as exc:                                       # noqa: BLE001
        RUNS['errors'].append(f'{type(exc).__name__}: {exc}')
        raise
    RUNS['completed'] += 1
    return ev


# ------------------------------------------------------------------ independent teacher-forced recomputation (G6)
def independent_tf(key, m, ind, seq, first, arch):
    """Separate hook code and hand-written SAEs: GPT-2 via a TransformerLens hook written here, Gemma via a forward
    pre-hook on layer 13 (its input = the layer-12 output). Returns log-probs (float64) at first..T-2 and x, x_hat, L0."""
    t = torch.tensor([seq], device='cuda')
    cap = {}
    if key == 'gpt2':
        def hook(resid, hook):
            cap['x'] = resid[0, 1:].double().clone()
            if arch is not None:
                x_hat, l0 = ind.sae(arch, resid[0, 1:].float())
                cap['x_hat'], cap['l0'] = x_hat.double(), l0
                resid = resid.clone()
                resid[0, 1:] = x_hat.to(resid.dtype)
            return resid
        with torch.inference_mode():
            logits = m.model.run_with_hooks(t, fwd_hooks=[(f'blocks.{m.layer}.hook_resid_pre', hook)])
    else:
        def pre_hook(_m, args, kwargs):
            h = args[0] if args else kwargs['hidden_states']
            cap['x'] = h[0, 1:].double().clone()
            if arch is None:
                return None
            x_hat, l0 = ind.sae(arch, h[0, 1:].float())
            cap['x_hat'], cap['l0'] = x_hat.double(), l0
            new = h.clone()
            new[0, 1:] = x_hat.to(h.dtype)
            if args:
                return (new,) + tuple(args[1:]), kwargs
            kwargs['hidden_states'] = new
            return args, kwargs
        hd = m.model.model.layers[lv.GEMMA_LAYER + 1].register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            with torch.inference_mode():
                logits = m.model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False).logits
        finally:
            hd.remove()
    return logits[0, first:-1].double().log_softmax(-1), cap


def independent_metrics(key, m, ind, plan, orig_ids, arch):
    seq = plan.ids + orig_ids
    first = len(plan.ids) - 1
    tgt = torch.tensor(seq[first + 1:], device='cuda')
    lo, _ = independent_tf(key, m, ind, seq, first, None)
    ls, cap = independent_tf(key, m, ind, seq, first, arch)
    x, xh = cap['x'], cap['x_hat']
    kl_pos = (lo.exp() * (lo - ls)).sum(-1)
    return {
        'kl': float(kl_pos.mean()), 'kl_first': float(kl_pos[0]),
        'top1_agreement': float((ls.argmax(-1) == lo.argmax(-1)).double().mean()),
        'nll_increase': float((lo.gather(1, tgt[:, None]) - ls.gather(1, tgt[:, None])).mean()),
        'cosine': float(torch.nn.functional.cosine_similarity(x, xh, dim=-1).mean()),
        'normalized_error': float((x - xh).square().sum() / x.square().sum()),
        'l0': float(cap['l0'].double().mean()),
    }


def gpt2_hand_saes(m):
    ind = vl.GPT2Independent.__new__(vl.GPT2Independent)          # its SAE code only; no HF model needed here
    ind.L, ind.ck = m.layer, {}
    for a, e in m.entries.items():
        ck = torch.load(m.svc.root / e['path'], map_location='cuda', weights_only=False)
        ind.ck[a] = (ck['model_state_dict'], int((ck.get('config') or {}).get('target_l0', 128)))
    return ind


# ------------------------------------------------------------------ main
def main():
    if g.GEN_REPORT.exists():
        sys.exit(f'{g.GEN_REPORT.relative_to(REPO)} exists; move it aside to re-verify')
    code_hash = g.gen_code_hash()
    L = lv.Live()
    L.load()
    if any(s != 'ready' for s in L.status.values()):
        sys.exit(f'models not ready: {L.errors}')
    ads = {k: g.ADAPTERS[k](L.models[k]) for k in ('gpt2', 'gemma')}
    inds = {'gpt2': gpt2_hand_saes(L.models['gpt2']), 'gemma': vl.GemmaIndependent(L.models['gemma'])}

    g1, g2, g3, g4, g5, g6 = [], [], [], [], [], []
    for key, ad in ads.items():
        m, tol = L.models[key], TOL[key]
        fns = ad.sae_fns()
        for pi, text in enumerate(PROMPTS):
            try:
                plan = g.prepare(m, key, text, REQUESTED)
            except lv.InputError as exc:
                g5.append({'model': key, 'prompt': pi, 'refused': str(exc), 'ok': key == 'gpt2' and pi == 5})
                continue
            print(f'[{key} p{pi}] n_prompt={plan.n_prompt} budget={plan.budget}', flush=True)
            pred = L.predict(key, text)
            ad.replaced = []
            t0 = time.perf_counter()
            ev = generate(ad, plan, extra_fns={'identity': identity})
            dt = time.perf_counter() - t0
            replaced, ad.replaced = ad.replaced, None
            streams = {s.name: s for s in ev[-1][1]['streams']}
            orig = streams['original']

            # G1 first token = displayed argmax of /api/predict; prefill log-probs = next-token pipeline
            want = {'original': pred['original_top']['token_id'],
                    **{r['arch']: r['top'][0]['token_id'] for r in pred['saes'] if r['available']}}
            for name, fn in [('original', None), *fns.items()]:
                lp_c = ad.forward(plan.ids, ad.new_cache(), fn, prefill=True).log_softmax(-1)
                d = float((lp_c - reference_lp(key, m, plan.ids, fn)).abs().max())
                g1.append({'model': key, 'prompt': pi, 'stream': name, 'first': streams[name].ids[0],
                           'predict_top': want[name], 'max_abs_dlogp_prefill': d,
                           'ok': streams[name].ids[0] == want[name] and d <= tol['prefill']})

            # G2 cached = uncached reference, every stream at the full budget
            for name, fn in [('original', None), *fns.items()]:
                s = streams[name]
                rt, rc, rm = reference_generate(key, m, plan, fn, ad.eos)
                j = 0
                while j < min(len(s.ids), len(rt)) and s.ids[j] == rt[j]:
                    j += 1
                diverged = j < max(len(s.ids), len(rt))
                near_tie = diverged and j < len(rm) and rm[j] <= tol['margin']
                dmax = max((abs(s.chosen_lp[k] - rc[k]) for k in range(j)), default=0.0)
                row = {'model': key, 'prompt': pi, 'stream': name, 'n': len(s.ids), 'n_ref': len(rt),
                       'matched': j, 'diverged': diverged, 'near_tie': near_tie,
                       'ref_margin_at_divergence': rm[j] if diverged and j < len(rm) else None,
                       'max_abs_dlogp_chosen': dmax, 'min_ref_margin': min(rm)}
                ok_lp = dmax <= tol['chosen']
                if not ok_lp and not diverged and key == 'gpt2' and name in lv.ARCHS:
                    row['feature_set_explanation'] = explain_by_feature_set(m, ad, plan, name, s.ids, s.chosen_lp, tol['chosen'])
                    ok_lp = row['feature_set_explanation']['explained']
                row['ok'] = (not diverged or near_tie) and ok_lp
                g2.append(row)

            # G3 identity stream = original
            idn = streams['identity']
            g3.append({'model': key, 'prompt': pi, 'identical': idn.ids == orig.ids,
                       'max_abs_dlogp': max(abs(a - b) for a, b in zip(idn.chosen_lp, orig.chosen_lp)),
                       'ok': idn.ids == orig.ids})

            # G4 positions: prefill replaces 1..n-1 (BOS kept), each decode step its one new position
            spliced = [n for n in streams if n != 'original']
            pre = [r for r in replaced if r[0] == 1]
            dec = [r for r in replaced if r[0] == 0]
            n_dec = sum(len(streams[n].ids) - 1 for n in spliced)
            ok4 = (len(pre) == len(spliced) and all(r == (1, plan.n_prompt, plan.n_prompt + 1) for r in pre)
                   and all(r == (0, 1, 1) for r in dec) and len(dec) == n_dec)
            g4.append({'model': key, 'prompt': pi, 'prefill_calls': len(pre), 'decode_calls': len(dec),
                       'expected_decode_calls': n_dec, 'ok': ok4})

            # G5 context and stop rules
            lim = g.LIMIT[key]
            for s in streams.values():
                stop_ok = s.stop == 'eos' or s.stop == ('context_limit' if plan.context_cut else 'length')
                g5.append({'model': key, 'prompt': pi, 'stream': s.name, 'n_prompt': plan.n_prompt,
                           'n_generated': len(s.ids), 'stop': s.stop,
                           'ok': plan.n_prompt + len(s.ids) <= lim and len(s.ids) <= plan.budget
                           and plan.budget == min(REQUESTED, lim - plan.n_prompt) and stop_ok})

            # G6 teacher-forced metrics: production vs independent; first position = next-token KL
            tf = g.teacher_forced(ad, plan, orig.ids, LOCK, list(fns))
            for a in fns:
                ind = independent_metrics(key, m, inds[key], plan, orig.ids, a)
                pk = next(r for r in pred['saes'] if r['arch'] == a)['metrics']['kl']
                diffs = {k: abs(tf[a][k] - ind[k]) for k in ind}
                g6.append({'model': key, 'prompt': pi, 'arch': a, 'production': tf[a], 'independent': ind,
                           'max_abs_diff': max(diffs.values()), 'kl_first_vs_predict': abs(tf[a]['kl_first'] - pk),
                           'ok': max(diffs.values()) <= tol['tf'] and abs(tf[a]['kl_first'] - pk) <= tol['tf']})

            RESULTS[f'{key}/p{pi}'] = {'n_prompt': plan.n_prompt, 'budget': plan.budget, 'seconds_with_identity': round(dt, 2),
                                       'texts': {n: s.text for n, s in streams.items()},
                                       'stops': {n: s.stop for n, s in streams.items()}}
            torch.cuda.empty_cache()

    # input refusals (G5): over-limit prompt, no room left, invalid length
    m2 = L.models['gpt2']
    full = 'a' + ' a' * 126
    assert len(m2.tokenize(full)) - 1 == 127
    for label, fn_ in [('no room left (127 GPT-2 tokens)', lambda: g.prepare(m2, 'gpt2', full, 64)),
                       ('invalid length 100', lambda: g.prepare(m2, 'gpt2', 'Hello', 100))]:
        try:
            fn_()
            g5.append({'check': label, 'ok': False})
        except lv.InputError as exc:
            g5.append({'check': label, 'refused': str(exc), 'ok': True})
    one = g.prepare(m2, 'gpt2', 'a' + ' a' * 125, 64)
    g5.append({'check': '126 GPT-2 tokens -> budget 1', 'budget': one.budget, 'ok': one.budget == 1 and one.context_cut})

    gate('G1 first token and prefill = next-token pipeline', all(r['ok'] for r in g1), n=len(g1),
         max_abs_dlogp={k: max(r['max_abs_dlogp_prefill'] for r in g1 if r['model'] == k) for k in ads}, rows=g1)
    gate('G2 KV-cached = uncached reference (with deviation 1)', all(r['ok'] for r in g2), n=len(g2),
         explained_by_feature_set=[{k: r[k] for k in ('model', 'prompt', 'stream', 'max_abs_dlogp_chosen', 'feature_set_explanation')}
                                   for r in g2 if 'feature_set_explanation' in r],
         divergences=[r for r in g2 if r['diverged']],
         tokens_compared=sum(r['matched'] for r in g2),
         max_abs_dlogp_chosen={k: max(r['max_abs_dlogp_chosen'] for r in g2 if r['model'] == k) for k in ads}, rows=g2)
    gate('G3 identity stream = original', all(r['ok'] for r in g3), rows=g3)
    gate('G4 replaced positions', all(r['ok'] for r in g4), rows=g4)
    gate('G5 context limits, budgets, stop rules, refusals', all(r['ok'] for r in g5), rows=g5)
    gate('G6 teacher-forced metrics: independent recomputation and next-token KL', all(r['ok'] for r in g6),
         max_abs_diff={k: max(r['max_abs_diff'] for r in g6 if r['model'] == k) for k in ads},
         max_kl_first_vs_predict={k: max(r['kl_first_vs_predict'] for r in g6 if r['model'] == k) for k in ads}, rows=g6)

    # G7 repeatability (bit-identical tokens and log-probs)
    g7 = []
    for key, ad in ads.items():
        for text in PROMPTS[:2]:
            plan = g.prepare(L.models[key], key, text, 64)
            a = {s.name: (s.ids, s.chosen_lp) for s in generate(ad, plan)[-1][1]['streams']}
            b = {s.name: (s.ids, s.chosen_lp) for s in generate(ad, plan)[-1][1]['streams']}
            g7.append({'model': key, 'prompt': text, 'ok': a == b})
    gate('G7 repeatability', all(r['ok'] for r in g7), rows=g7)

    # G8 latency, memory, reliability (recorded)
    lat = []
    for key, ad in ads.items():
        m = L.models[key]
        plan = g.prepare(m, key, PROMPTS[0], 64)
        generate(ad, plan)                                         # warm-up
        for n in g.LENGTHS:
            plan = g.prepare(m, key, PROMPTS[0], n)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            ev = generate(ad, plan)
            t1 = time.perf_counter()
            summ = g.summary(ad, plan, ev[-1][1], LOCK)
            t2 = time.perf_counter()
            lat.append({'model': key, 'requested': n, 'budget': plan.budget, 'streams': len(ev[-1][1]['streams']),
                        'steps': sum(1 for e in ev if e[0] == 'step'), 'prefill_ms': ev[-1][1]['prefill_ms'],
                        'ms_per_step': round(ev[-1][1]['decode_ms'] / max(1, plan.budget), 1),
                        'generation_s': round(t1 - t0, 2), 'metrics_s': round(t2 - t1, 2),
                        'peak_extra_gb': round((torch.cuda.max_memory_allocated() - base) / 2**30, 3),
                        'resident_gb': round(base / 2**30, 2), 'stops': {k: v['stop'] for k, v in summ['streams'].items()}})
            print(json.dumps(lat[-1]), flush=True)
    gate('G8 latency, memory and reliability recorded', RUNS['completed'] == RUNS['attempted'], runs=RUNS, latency=lat,
         gpu_peak_allocated_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))

    critical = [k for k in GATES]
    report = {'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'gen_code_hash': code_hash,
              'live_code_hash': lv.live_code_hash(), 'passed': all(GATES[c]['pass'] for c in critical),
              'critical_gates': critical, 'tolerances': TOL, 'prompts': PROMPTS, 'requested': REQUESTED,
              'decoding': 'greedy', 'environment': {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)},
              'gates': GATES, 'prompt_results': RESULTS}
    g.GEN_REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    print(f"\n{'PASSED' if report['passed'] else 'FAILED'}: wrote {g.GEN_REPORT.relative_to(REPO)}")
    sys.exit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
