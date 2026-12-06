"""Verification gates L1-L8 for the three-architecture playground (splice_lab/backend/live.py).

Writes data/live_verification.json; the API answers /api/predict only if it passed for the current live_code_hash().
Plan and gate definitions: splice_lab/PROGRESS.md ("Live playground", "Three-architecture playground").
Run from the repository root (CUDA), with the API stopped:
    source splice_lab/.env; export SPLICE_LAB_ARTIFACT_ROOT
    $SPLICE_LAB_VENV/bin/python splice_lab/scripts/verify_live.py
Refuses to overwrite an existing report (move it aside to re-verify, e.g. after a code change).
"""
from __future__ import annotations

import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import csv  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from splice_lab.backend import live as lv  # noqa: E402

REPO, DATA = lv.REPO, lv.REPO / 'splice_lab/data'

# Written before the first run (unchanged since the first playground verification).
ARBITRARY = [
    'I',
    'Hello, my name is',
    'def fibonacci(n):\n    if n <',
    'The quick brown fox jumps over the lazy',
    'Der Hauptbahnhof in München ist',
    '2 + 2 =',
    'Emojis like 🙂 are',
    'In conclusion, the results of the experiment suggest that',
    'The weather today is   ',                                          # trailing whitespace (stripped)
    'My favourite colour is blue because',
    ' '.join(['The committee met again on Tuesday to discuss the budget.'] * 10) + ' After the meeting, the chair said',
    ' '.join(['Researchers in the lab measured the temperature of the samples every hour.'] * 45) + ' The final reading was',
]
TOL = 1e-4
GATES, RESULTS = {}, {}


def gate(name, ok, **detail):
    GATES[name] = {'pass': bool(ok), **detail}
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {json.dumps(detail, ensure_ascii=False)[:300]}", flush=True)


def strip(r):
    return {k: v for k, v in r.items() if k != 'elapsed_ms'}


# ------------------------------------------------------------------------------------------ independent paths
class GPT2Independent:
    """HF GPT2LMHeadModel; a pre-hook on block L centres the residual (TL = HF minus per-token mean), applies a
    hand-written SAE (ReLU / TopK / JumpReLU, from the raw state dict) at every non-BOS position and adds the mean back."""

    def __init__(self, m):
        from transformers import GPT2LMHeadModel
        self.hf = GPT2LMHeadModel.from_pretrained('gpt2').to('cuda').eval()
        self.L = m.layer
        self.ck = {}
        for a, e in m.entries.items():
            ck = torch.load(m.svc.root / e['path'], map_location='cuda', weights_only=False)
            self.ck[a] = (ck['model_state_dict'], int((ck.get('config') or {}).get('target_l0', 128)))

    def sae(self, a, x):
        sd, k = self.ck[a]
        pre = (x - sd['output_bias']) @ sd['encoder.weight'].T + sd['encoder.bias']
        if a == 'relu':
            z = F.relu(pre)
        elif a == 'topk':
            v, i = F.relu(pre).topk(k, -1)
            z = torch.zeros_like(pre).scatter(-1, i, v)
        else:
            z = F.relu(pre) * (pre > sd['log_threshold'].exp())
        return z @ sd['decoder.weight'].T + sd['output_bias'], (z > 0).sum(-1)

    def run(self, ids, a=None):
        t = torch.tensor([ids], device='cuda')
        cap = {}

        def pre_hook(_m, args, kwargs):
            h = args[0] if args else kwargs['hidden_states']
            mu = h.mean(-1, keepdim=True)
            cap['x'] = (h - mu)[0, 1:].clone()
            if a is None:
                return None
            new = h.clone()
            new[:, 1:] = self.sae(a, (h - mu)[:, 1:])[0] + mu[:, 1:]
            if args:
                return (new,) + tuple(args[1:]), kwargs
            kwargs['hidden_states'] = new
            return args, kwargs
        hd = self.hf.transformer.h[self.L].register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            with torch.inference_mode():
                return self.hf(t).logits[0, -1].double().log_softmax(-1), cap['x']
        finally:
            hd.remove()


class GemmaIndependent:
    """Same model object, other route: forward PRE-hook on layer L+1 (its input = layer L output) and a hand-written
    JumpReLU from the raw params.npz."""

    def __init__(self, m):
        from huggingface_hub import hf_hub_download
        i = m.info['jumprelu']
        with np.load(hf_hub_download(repo_id=i['hf_repo'], filename=f"{i['sae_id']}/params.npz", revision=i['hf_revision'])) as z:
            self.W = {k: torch.as_tensor(z[k], dtype=torch.float32, device='cuda') for k in ('W_enc', 'b_enc', 'W_dec', 'b_dec', 'threshold')}
        self.m = m

    def sae(self, a, x):
        W = self.W
        pre = x @ W['W_enc'] + W['b_enc']
        f = torch.relu(pre) * (pre > W['threshold'])
        return f @ W['W_dec'] + W['b_dec'], (f != 0).sum(-1)

    def run(self, ids, a=None):
        t = torch.tensor([ids], device='cuda')
        cap = {}

        def pre_hook(_m, args, kwargs):
            h = args[0] if args else kwargs['hidden_states']
            cap['x'] = h[0, 1:].float().clone()
            if a is None:
                return None
            new = h.clone()
            new[:, 1:] = self.sae(a, h[:, 1:].float())[0].to(h.dtype)
            if args:
                return (new,) + tuple(args[1:]), kwargs
            kwargs['hidden_states'] = new
            return args, kwargs
        hd = self.m.model.model.layers[lv.GEMMA_LAYER + 1].register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            with torch.inference_mode():
                return self.m.model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False).logits[0, -1].float().log_softmax(-1).double(), cap['x']
        finally:
            hd.remove()


def compare_independent(r, ind, ids):
    """Every displayed number of every available SAE against the independent path."""
    lo, x = ind.run(ids)
    po = lo.exp()
    out = {'original_top_same': int(po.argmax()) == r['original_top']['token_id'],
           'd_original_p': abs(float(po.max()) - r['original_top']['p'])}
    ok = out['original_top_same'] and out['d_original_p'] <= TOL
    for s in r['saes']:
        if not s['available']:
            continue
        a = s['arch']
        ls, _ = ind.run(ids, a)
        ps_ = ls.exp()
        with torch.inference_mode():
            xh, l0 = ind.sae(a, x)
        xd, xhd = x.double(), xh.double()
        m = s['metrics']
        i_o = int(po.argmax())
        d = {
            'top5_same': ps_.topk(lv.TOP).indices.tolist() == [t['token_id'] for t in s['top']],
            'max_dp': max(abs(t['p'] - float(ps_[t['token_id']])) for t in s['top']),
            'd_kl': abs(m['kl'] - float((po * (lo - ls)).sum())),
            'same_top_token_equal': m['same_top_token'] == (int(ps_.argmax()) == i_o),
            'd_confidence': abs(m['confidence_change'] - float(ps_[i_o] - po[i_o])),
            'd_cosine': abs(m['cosine'] - float(F.cosine_similarity(xd, xhd, dim=-1).mean())),
            'd_normalized_error': abs(m['normalized_error'] - float((xd - xhd).pow(2).sum() / xd.pow(2).sum())),
            'd_l0': abs(m['l0'] - float(l0.double().mean())),
        }
        d['ok'] = (d['top5_same'] and d['same_top_token_equal'] and d['d_l0'] <= 0.05
                   and all(d[k] <= TOL for k in ('max_dp', 'd_kl', 'd_confidence', 'd_cosine', 'd_normalized_error')))
        out[a] = d
        ok = ok and d['ok']
    out['ok'] = ok
    return out


def check_positions(key, m, text):
    """Inspect each spliced activation itself: BOS unchanged, every other position equal to that SAE's output."""
    ids = m.tokenize(text)
    rows = {}
    if key == 'gpt2':
        toks, _ = m.rs.pad([ids], ids[0])
        x = m.sp.resid(toks, m.layer)[0]
        hp = f'blocks.{m.layer}.hook_resid_pre'
        mask = torch.arange(len(ids), device='cuda')[None] >= 1
        for a, sae in m.saes.items():
            seen = {}

            def splice(resid, hook, sae=sae):                       # same operation as Splicer.logprobs
                resid[mask] = m.rs.sae_fn(sae)(resid[mask].float()).to(resid.dtype)
                return resid

            def grab(resid, hook, seen=seen):
                seen['r'] = resid[0].clone()
                return resid
            with torch.inference_mode():
                m.model.run_with_hooks(toks.to('cuda'), fwd_hooks=[(hp, splice), (hp, grab)])
                x_hat = sae(x[1:])[0]
            new = seen['r']
            rows[a] = {'bos_unchanged': bool(torch.equal(new[0], x[0])), 'replaced_equal_sae_output': bool(torch.equal(new[1:], x_hat)),
                       'n_replaced': int(new.shape[0] - 1)}
    else:
        t = torch.tensor([ids], device='cuda')
        mask = m.ps.splice_mask(torch.ones_like(t))
        seen = {}

        def pre(_m, args, kwargs):
            seen['r'] = (args[0] if args else kwargs['hidden_states'])[0].clone()
        hd = m.model.model.layers[lv.GEMMA_LAYER + 1].register_forward_pre_hook(pre, with_kwargs=True)
        try:
            m.hook.set(None); m._run(t); x = m.hook.captured[0]
            m.hook.set(lambda v: m.sae(v.float())[0], mask); m._run(t)
        finally:
            m.hook.set(None); hd.remove()
        new = seen['r']
        with torch.inference_mode():
            x_hat = m.sae(x[1:].float())[0].to(x.dtype)
        rows['jumprelu'] = {'bos_unchanged': bool(torch.equal(new[0], x[0])), 'replaced_equal_sae_output': bool(torch.equal(new[1:], x_hat)),
                            'n_replaced': int(new.shape[0] - 1)}
    ok = all(v['bos_unchanged'] and v['replaced_equal_sae_output'] and v['n_replaced'] == len(ids) - 1 for v in rows.values())
    return {'prompt': text[:40], 'model': key, 'ok': ok, **rows}


def main():
    if lv.LIVE_REPORT.exists():
        raise SystemExit(f'{lv.LIVE_REPORT} exists; refusing to overwrite (move it aside to re-verify)')
    code_hash = lv.live_code_hash()
    torch.cuda.reset_peak_memory_stats()
    live = lv.Live()
    t0 = time.perf_counter()
    live.load()
    load_s = round(time.perf_counter() - t0, 1)
    if any(s != 'ready' for s in live.status.values()):
        raise SystemExit(f'load failed: {live.errors}')
    mem_loaded = torch.cuda.memory_allocated() / 2**30
    g, gm = live.models['gpt2'], live.models['gemma']

    # L1 checkpoint identities and comparability
    cat = {e['sae_id']: e for e in json.loads((DATA / 'catalog.json').read_text())['entries']}
    v5 = json.loads((lv.M6 / 'gates.json').read_text())['V5']['params_npz_sha256']
    runs = {r['checkpoint_sha256']: r for r in csv.DictReader(open(lv.GPT2_REF)) if r['intervention'] == 'sae_reconstruction'}
    ids_ok = all(lv.sha256(g.svc.root / g.entries[a]['path']) == cat[lv.GPT2_SAES[a]]['sha256'] for a in lv.ARCHS)
    comparable = {a: {'layer': g.entries[a]['layer'], 'width': g.entries[a]['d_sae'], 'seed': g.entries[a]['seed'],
                      'method': g.entries[a]['method'], 'l0_owt_val': float(runs[g.entries[a]['sha256']]['owt_val_recon__l0']),
                      'matched_10pct': runs[g.entries[a]['sha256']]['matched_10pct']} for a in lv.ARCHS}
    same = len({(c['layer'], c['width'], c['seed'], c['method']) for c in comparable.values()}) == 1
    matched = all(c['matched_10pct'] == 'True' and abs(c['l0_owt_val'] / 128 - 1) <= 0.10 for c in comparable.values())
    gj = gm.info['jumprelu']
    gate('L1 checkpoint identities and comparability',
         ids_ok and same and matched and gj['params_npz_sha256'] == v5[gj['sae_id']]
         and not gm.info['relu']['available'] and not gm.info['topk']['available'],
         gpt2=comparable, gemma={a: gm.info[a] for a in lv.ARCHS})

    # L2 live == verified SpliceService (all three GPT-2 SAEs) and == recordings (GPT-2 TopK; Gemma, fp32 vs bf16)
    rec_g = json.loads((DATA / 'demo_gpt2.json').read_text())
    rec_m = json.loads((DATA / 'demo_gemma.json').read_text())
    worst = {a: [0.0, 0.0] for a in lv.ARCHS}
    bad = []
    for e in rec_g['examples']:
        r = live.predict('gpt2', e['prompt'])
        for s in r['saes']:
            v = g.svc.splice(e['prompt'], lv.GPT2_SAES[s['arch']], 'all_non_bos', n_random=1, top_k=lv.TOP)['final']
            ref = sorted(v['top'], key=lambda t: -t['p_sae'])[:lv.TOP]
            dp = max(abs(a['p'] - b['p_sae']) for a, b in zip(s['top'], ref))
            dkl = abs(s['metrics']['kl'] - v['kl_sae'])
            worst[s['arch']] = [max(worst[s['arch']][0], dp), max(worst[s['arch']][1], dkl)]
            if [t['token_id'] for t in s['top']] != [t['token_id'] for t in ref] or dp > 1e-5 or dkl > 1e-5 \
                    or s['metrics']['same_top_token'] != v['top1_same_sae']:
                bad.append(f"{s['arch']}: {e['prompt']}")
            if s['arch'] == 'topk' and ([t['token'] for t in s['top']] != [t['token'] for t in e['with_sae']]
                                        or r['original_top']['token'] != e['without_sae'][0]['token']):
                bad.append(f"topk vs recording: {e['prompt']}")
    wm = 0.0
    for e in rec_m['examples']:
        r = live.predict('gemma', e['prompt'])
        s = r['saes'][2]
        if s['top'][0]['token'] != e['with_sae'][0]['token'] or r['original_top']['token'] != e['without_sae'][0]['token']:
            bad.append(f"gemma vs recording: {e['prompt']}")
        wm = max(wm, abs(s['top'][0]['p'] - e['with_sae'][0]['p']), abs(r['original_top']['p'] - e['without_sae'][0]['p']))
        if r['saes'][0]['available'] or r['saes'][1]['available'] or 'metrics' in r['saes'][0] or 'metrics' in r['saes'][1]:
            bad.append('gemma relu/topk carry results')
    gate('L2 live equals the verified computation and recordings', not bad and wm <= 0.03, failed=bad,
         gpt2_vs_SpliceService={a: {'max_dp': w[0], 'max_dkl': w[1]} for a, w in worst.items()},
         gemma_fp32_vs_bf16_recording={'max_dp_top': wm, 'tol': 0.03})

    # L3 independent recomputation, L4 positions, L5 repeatability (12 arbitrary prompts per model)
    indep = {'gpt2': GPT2Independent(g), 'gemma': GemmaIndependent(gm)}
    ind, rep, pos = {'gpt2': [], 'gemma': []}, [], []
    for key, m in (('gpt2', g), ('gemma', gm)):
        RESULTS[key] = []
        for text in ARBITRARY:
            try:
                r = live.predict(key, text)
            except lv.InputError as exc:
                ind[key].append({'prompt': text[:60], 'refused': str(exc)})
                continue
            d = compare_independent(r, indep[key], m.tokenize(text))
            ind[key].append({'prompt': text[:60], 'n_tokens': r['n_tokens'], **d})
            rep.append(all(strip(live.predict(key, text)) == strip(r) for _ in range(2)))
            pos.append(check_positions(key, m, text))
            RESULTS[key].append({'prompt': text, **strip(r)})
    n_ok = {k: sum(1 for d in v if d.get('ok')) for k, v in ind.items()}
    n_run = {k: sum(1 for d in v if 'ok' in d) for k, v in ind.items()}
    gate('L3 independent recomputation (arbitrary prompts)',
         all(n_ok[k] == n_run[k] and n_run[k] >= len(ARBITRARY) - 1 for k in ind), passed=n_ok, run=n_run, tol=TOL, rows=ind)
    gate('L4 every non-BOS position replaced, BOS untouched', all(c['ok'] for c in pos), rows=pos)
    gate('L5 repeated requests bit-identical', all(rep), n_prompts=len(rep), repeats=3)

    # L6 input handling (word * 700 = 700 tokens: over GPT-2's 127, within Gemma's 1023)
    cases = {}
    for key in ('gpt2', 'gemma'):
        for name, text in (('empty', ''), ('whitespace', '   \n'), ('too_many_chars', 'a' * 4001)):
            try:
                live.predict(key, text)
                cases[f'{key}:{name}'] = 'ACCEPTED'
            except lv.InputError as exc:
                cases[f'{key}:{name}'] = f'refused: {exc}'
        a, b = strip(live.predict(key, 'The weather today is')), strip(live.predict(key, 'The weather today is   '))
        cases[f'{key}:trailing_whitespace_identical'] = a == b
    try:
        live.predict('gpt2', ' '.join(['word'] * 700)); cases['gpt2:700_tokens'] = 'ACCEPTED'
    except lv.InputError as exc:
        cases['gpt2:700_tokens'] = f'refused: {exc}'
    cases['gemma:700_tokens_accepted'] = live.predict('gemma', ' '.join(['word'] * 700))['n_tokens'] == 700
    gate('L6 input handling', all(v is True or str(v).startswith('refused') for v in cases.values()), **cases)

    # L7 latency and memory (warm, 20 requests per model, short and long prompts)
    lat = {}
    for key in ('gpt2', 'gemma'):
        for name, text in (('short', 'The cat sat on the'), ('long', ARBITRARY[-2])):
            ts = []
            for _ in range(20):
                t = time.perf_counter(); live.predict(key, text); ts.append(1000 * (time.perf_counter() - t))
            ts.sort()
            lat[f'{key}:{name}'] = {'p50_ms': round(statistics.median(ts), 1), 'p95_ms': round(ts[18], 1),
                                    'n_tokens': len(live.models[key].tokenize(text)) - 1}
    t = time.perf_counter(); live.predict('gemma', ARBITRARY[-1]); lat['gemma:max_len_prompt_ms'] = round(1000 * (time.perf_counter() - t), 1)
    lat.update(load_seconds_both=load_s, gpu_allocated_after_load_gb=round(mem_loaded, 2),
               gpu_peak_allocated_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    gate('L7 latency and memory recorded', True, **lat)

    # L8 float32 research reproduction: R3 fp32 reference, layer 12, 16k/82, first 8 evaluation documents
    from huggingface_hub import hf_hub_download
    ps = gm.ps
    cfg = json.loads((lv.M6 / 'preregistration.json').read_text())
    man = [r for r in csv.DictReader(open(lv.M6 / 'sample_manifest.csv')) if r['set'] == 'eval'][:8]
    ref_csv = REPO / 'results/gemma2_pile/r3_gemma_scope_ladder/fp32_reference/per_doc_metrics.csv'
    ref = {r['rank']: r for r in csv.DictReader(open(ref_csv)) if r['condition'] == 'sae_splice' and r['sae_id'] == gj['sae_id']}
    d = cfg['data']
    texts = ps.load_lines(Path(hf_hub_download(repo_id=d['hf_dataset'], filename=d['file'], repo_type='dataset', revision=d['revision'])),
                          [int(r['line_index']) for r in man])
    rows = []
    for r in man:
        ids_l, _ = ps.truncate_with_bos(gm.tok.encode(texts[int(r['line_index'])]['text'], add_special_tokens=False),
                                        gm.tok.bos_token_id, int(cfg['tokenization']['max_tokens_including_bos']))
        assert ps.sha256_token_ids(ids_l) == r['token_ids_sha256']
        ids = torch.tensor([ids_l], device='cuda')
        am = torch.ones_like(ids)
        with live.lock:
            gm.hook.set(None); lo = gm._run(ids)
            gm.hook.set(lambda v: gm.sae(v.float())[0], ps.splice_mask(am)); ls = gm._run(ids)
            gm.hook.set(None)
        got = ps.behaviour_sums(lo, ls, ids, ps.prediction_mask(am))
        w = ref[r['rank']]
        row = {'rank': int(r['rank']), 'n_pred': got['n_pred'],
               'kl_sum': got['kl_sum'], 'kl_sum_r3_fp32': float(w['kl_sum']),
               'ce_new_sum': got['ce_new_sum'], 'ce_new_sum_r3_fp32': float(w['ce_new_sum']),
               'top1_agree': got['top1_agree'], 'top1_agree_r3_fp32': int(w['top1_agree'])}
        row['max_rel'] = max(abs(row['kl_sum'] / row['kl_sum_r3_fp32'] - 1), abs(row['ce_new_sum'] / row['ce_new_sum_r3_fp32'] - 1))
        row['ok'] = got['n_pred'] == int(w['n_pred']) and row['max_rel'] <= 1e-3 and abs(row['top1_agree'] - row['top1_agree_r3_fp32']) <= 1
        rows.append(row)
        del lo, ls
        torch.cuda.empty_cache()
    gate('L8 float32 reproduction of the R3 fp32 reference', all(r['ok'] for r in rows),
         max_rel=max(r['max_rel'] for r in rows), max_top1_diff=max(abs(r['top1_agree'] - r['top1_agree_r3_fp32']) for r in rows),
         src=str(ref_csv.relative_to(REPO)), rows=rows)
    GATES['L7 latency and memory recorded']['gpu_peak_allocated_gb_incl_1024_token_docs'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

    critical = [k for k in GATES if not k.startswith('L7')]
    report = {'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'live_code_hash': code_hash,
              'passed': all(GATES[c]['pass'] for c in critical), 'critical_gates': critical,
              'environment': {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)},
              'gates': GATES, 'arbitrary_prompt_results': RESULTS}
    lv.LIVE_REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    print(f"\n{'PASSED' if report['passed'] else 'FAILED'}: wrote {lv.LIVE_REPORT.relative_to(REPO)}")
    sys.exit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
