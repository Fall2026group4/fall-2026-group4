"""Verification gates L1-L8 for the live playground (splice_lab/backend/live.py). Writes data/live_verification.json.

The server answers /api/predict only if this report passed for the current live_code_hash(). Plan and gate definitions:
splice_lab/PROGRESS.md, "Live playground". Run from the repository root (CUDA), with the server stopped:
    source splice_lab/.env; export SPLICE_LAB_ARTIFACT_ROOT
    $SPLICE_LAB_VENV/bin/python splice_lab/scripts/verify_live.py
Refuses to overwrite an existing report (move it aside to re-verify, e.g. after a code change).
"""
from __future__ import annotations

import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import gc  # noqa: E402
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

# Written before the first run. Arbitrary inputs of the kinds visitors may type.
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
TOL = {'gpt2': {'record': 1e-5, 'indep': 1e-4}, 'gemma': {'record': 0.03, 'indep': 1e-4}}   # gemma record: bf16 recordings vs fp32 live
RESULTS, GATES = {}, {}


def gate(name, ok, **detail):
    GATES[name] = {'pass': bool(ok), **detail}
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {json.dumps(detail, ensure_ascii=False)[:300]}", flush=True)


def strip(r):
    return {k: v for k, v in r.items() if k != 'elapsed_ms'}


# ---------------------------------------------------------------------------------------- independent paths
def gpt2_independent(m: 'lv.GPT2Live', ids):
    """HF GPT2LMHeadModel; pre-hook on block L centres the residual (TL = HF minus per-token mean), applies a
    hand-written TopK SAE at every non-BOS position, adds the mean back. fp64 softmax."""
    from transformers import GPT2LMHeadModel
    if not hasattr(gpt2_independent, 'hf'):
        gpt2_independent.hf = GPT2LMHeadModel.from_pretrained('gpt2').to('cuda').eval()
        ck = torch.load(m.svc.root / m.entry['path'], map_location='cuda', weights_only=False)
        gpt2_independent.sd = ck['model_state_dict']
        gpt2_independent.k = int((ck.get('config') or {}).get('target_l0', 128))
    hf, sd, k, L = gpt2_independent.hf, gpt2_independent.sd, gpt2_independent.k, m.layer

    def sae(x):
        pre = (x - sd['output_bias']) @ sd['encoder.weight'].T + sd['encoder.bias']
        v, i = F.relu(pre).topk(k, -1)
        return torch.zeros_like(pre).scatter(-1, i, v) @ sd['decoder.weight'].T + sd['output_bias']

    t = torch.tensor([ids], device='cuda')
    cap = {}

    def run(splice):
        def pre_hook(_m, args, kwargs):
            h = args[0] if args else kwargs['hidden_states']
            mu = h.mean(-1, keepdim=True)
            cap['x'] = (h - mu)[0, 1:].clone()
            if not splice:
                return None
            new = h.clone()
            new[:, 1:] = sae((h - mu)[:, 1:]) + mu[:, 1:]
            if args:
                return (new,) + tuple(args[1:]), kwargs
            kwargs['hidden_states'] = new
            return args, kwargs
        hd = hf.transformer.h[L].register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            with torch.inference_mode():
                return hf(t).logits[0, -1].double().log_softmax(-1)
        finally:
            hd.remove()
    lo, ls = run(False), run(True)
    x = cap['x'].double()
    return lo, ls, x[-1], sae(cap['x'])[-1].double()


def gemma_independent(m: 'lv.GemmaLive', ids, params):
    """Same model object, other route: forward PRE-hook on layer L+1 (its input = layer L output), hand-written JumpReLU
    from the raw npz; float32 softmax of the (float32) logits."""
    W_enc, b_enc, W_dec, b_dec, thr = (torch.as_tensor(params[k], dtype=torch.float32, device='cuda')
                                       for k in ('W_enc', 'b_enc', 'W_dec', 'b_dec', 'threshold'))

    def jr(x):
        pre = x @ W_enc + b_enc
        return (pre * (pre > thr)) @ W_dec + b_dec
    t = torch.tensor([ids], device='cuda')
    cap = {}

    def run(splice):
        def pre_hook(_m, args, kwargs):
            h = args[0] if args else kwargs['hidden_states']
            cap['x'] = h[0, 1:].float().clone()
            if not splice:
                return None
            new = h.clone()
            new[:, 1:] = jr(h[:, 1:].float()).to(h.dtype)
            if args:
                return (new,) + tuple(args[1:]), kwargs
            kwargs['hidden_states'] = new
            return args, kwargs
        hd = m.model.model.layers[lv.GEMMA_LAYER + 1].register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            with torch.inference_mode():
                return m.model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False).logits[0, -1].float().log_softmax(-1).double()
        finally:
            hd.remove()
    lo, ls = run(False), run(True)
    return lo, ls, cap['x'][-1].double(), jr(cap['x'])[-1].double()   # model in fp32 (live config)


def check_positions(key, m, text):
    """Inspect the spliced activation itself: BOS unchanged, every other position equal to the SAE output."""
    ids = m.tokenize(text)
    if key == 'gpt2':
        toks, lens = m.rs.pad([ids], ids[0])
        x = m.sp.resid(toks, m.layer)[0]
        seen = {}
        hp = f'blocks.{m.layer}.hook_resid_pre'
        mask = torch.arange(len(ids), device='cuda')[None] >= 1
        def splice(resid, hook):                                   # same operation as Splicer.logprobs
            resid[mask] = m.rs.sae_fn(m.sae)(resid[mask].float()).to(resid.dtype)
            return resid
        def grab(resid, hook):
            seen['r'] = resid[0].clone()
            return resid
        with torch.inference_mode():
            m.model.run_with_hooks(toks.to('cuda'), fwd_hooks=[(hp, splice), (hp, grab)])
        new = seen['r']
        x_hat = m.sae(x[1:])[0]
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
        x_hat = m.sae(x[1:].float())[0].to(x.dtype)
    return {'bos_unchanged': bool(torch.equal(new[0], x[0])), 'n_replaced': int(new.shape[0] - 1),
            'replaced_equal_sae_output': bool(torch.equal(new[1:], x_hat.to(new.dtype))), 'n_tokens': len(ids) - 1}


def compare_independent(key, r, lo, ls, x, xh, tol):
    po, ps_ = lo.exp(), ls.exp()
    top_o, top_s = po.topk(lv.TOP).indices.tolist(), ps_.topk(lv.TOP).indices.tolist()
    d = {
        'top5_without_same': top_o == [t['token_id'] for t in r['without_sae']],
        'top5_with_same': top_s == [t['token_id'] for t in r['with_sae']],
        'max_dp': max(max(abs(t['p_without'] - float(po[t['token_id']])), abs(t['p_with'] - float(ps_[t['token_id']])))
                      for t in r['union']),
        'd_kl': abs(r['metrics']['kl'] - float((po * (lo - ls)).sum())),
        'd_cosine': abs(r['metrics']['cosine'] - float(F.cosine_similarity(x, xh, dim=0))),
        'd_relative_error': abs(r['metrics']['relative_error'] - float((x - xh).pow(2).sum() / x.pow(2).sum())),
    }
    d['ok'] = (d['top5_without_same'] and d['top5_with_same'] and d['max_dp'] <= tol and d['d_kl'] <= tol
               and d['d_cosine'] <= tol and d['d_relative_error'] <= tol)
    return d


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

    # L1 checkpoint identities
    cat = {e['sae_id']: e for e in json.loads((DATA / 'catalog.json').read_text())['entries']}
    g = live.models['gpt2']
    gm = live.models['gemma']
    v5 = json.loads((lv.M6 / 'gates.json').read_text())['V5']['params_npz_sha256']
    gate('L1 checkpoint identities',
         lv.sha256(g.svc.root / g.entry['path']) == cat[lv.GPT2_SAE]['sha256'] and gm.identity['params_npz_sha256'] == v5[gm.identity['sae_id']],
         gpt2=g.identity, gemma=gm.identity)

    # L2 live == verified recordings
    rec_rows = {}
    for key, f in (('gpt2', 'demo_gpt2.json'), ('gemma', 'demo_gemma.json')):
        rec = json.loads((DATA / f).read_text())
        worst_p = worst_kl = 0.0
        bad = []
        for e in rec['examples']:
            r = live.predict(key, e['prompt'])
            if key == 'gpt2':     # same code and precision: identical top-5 lists
                same = ([t['token'] for t in r['without_sae']] == [t['token'] for t in e['without_sae']]
                        and [t['token'] for t in r['with_sae']] == [t['token'] for t in e['with_sae']])
            else:                 # fp32 live vs bf16 recording: identical top token on both sides; |dp| <= 0.03
                same = r['without_sae'][0]['token'] == e['without_sae'][0]['token'] and r['with_sae'][0]['token'] == e['with_sae'][0]['token']
            if key == 'gpt2':
                dp = max(abs(a['p'] - b['p']) for side in ('without_sae', 'with_sae') for a, b in zip(r[side], e[side]))
            else:
                u = {t['token']: t for t in r['union']}
                dp = max([abs(u[t['token']]['p_without'] - t['p']) for t in e['without_sae'] if t['token'] in u]
                         + [abs(u[t['token']]['p_with'] - t['p']) for t in e['with_sae'] if t['token'] in u])
            dkl = abs(r['metrics']['kl'] - e['kl_final'])
            worst_p, worst_kl = max(worst_p, dp), max(worst_kl, dkl)
            if not same or dp > TOL[key]['record'] or (key == 'gpt2' and dkl > TOL[key]['record']):
                bad.append(e['prompt'])
        rec_rows[key] = {'n': len(rec['examples']), 'max_dp': worst_p, 'max_dkl': worst_kl, 'failed': bad, 'tol': TOL[key]['record']}
    gate('L2 live equals verified recordings', all(not v['failed'] for v in rec_rows.values()), **rec_rows)

    # L3 independent recomputation, L4 positions, L5 repeatability
    with np.load(Path(__import__('huggingface_hub').hf_hub_download(
            repo_id=gm.identity['hf_repo'], filename=f"{gm.identity['sae_id']}/params.npz", revision=gm.identity['hf_revision']))) as z:
        params = {k: z[k] for k in z.files}
    ind, rep, pos = {'gpt2': [], 'gemma': []}, [], []
    for key, m in (('gpt2', g), ('gemma', gm)):
        RESULTS[key] = []
        for text in ARBITRARY:
            try:
                r = live.predict(key, text)
            except lv.InputError as exc:
                ind[key].append({'prompt': text[:60], 'refused': str(exc)})
                continue
            ids = m.tokenize(text)
            lo, ls, x, xh = (gpt2_independent(m, ids) if key == 'gpt2' else gemma_independent(m, ids, params))
            d = compare_independent(key, r, lo, ls, x, xh, TOL[key]['indep'])
            ind[key].append({'prompt': text[:60], 'n_tokens': r['n_tokens'], **d})
            again = [strip(live.predict(key, text)) for _ in range(2)]
            rep.append(all(a == strip(r) for a in again))
            c = check_positions(key, m, text)
            pos.append({'prompt': text[:40], 'model': key, **c})
            RESULTS[key].append({'prompt': text, **strip(r)})
    n_ok = {k: sum(1 for d in v if d.get('ok')) for k, v in ind.items()}
    n_run = {k: sum(1 for d in v if 'ok' in d) for k, v in ind.items()}
    gate('L3 independent recomputation (arbitrary prompts)',
         all(n_ok[k] == n_run[k] and n_run[k] >= len(ARBITRARY) - 1 for k in ind),
         passed=n_ok, run=n_run, tol={k: TOL[k]['indep'] for k in TOL}, rows=ind)
    gate('L4 every non-BOS position replaced, BOS untouched',
         all(c['bos_unchanged'] and c['replaced_equal_sae_output'] and c['n_replaced'] == c['n_tokens'] for c in pos), rows=pos)
    gate('L5 repeated requests bit-identical', all(rep), n_prompts=len(rep), repeats=3)

    # L6 input handling
    cases = {}
    for key, m in (('gpt2', g), ('gemma', gm)):
        for name, text in (('empty', ''), ('whitespace', '   \n'), ('too_long', 'word ' * 1200), ('too_many_chars', 'a' * 4001)):
            try:
                live.predict(key, text)
                cases[f'{key}:{name}'] = 'ACCEPTED'
            except lv.InputError as exc:
                cases[f'{key}:{name}'] = f'refused: {exc}'
        a, b = strip(live.predict(key, 'The weather today is')), strip(live.predict(key, 'The weather today is   '))
        cases[f'{key}:trailing_whitespace_identical'] = a == b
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
                                    'n_tokens': live.models[key].tokenize(text).__len__() - 1}
    t = time.perf_counter(); live.predict('gemma', ARBITRARY[-1]); lat['gemma:max_len_prompt_ms'] = round(1000 * (time.perf_counter() - t), 1)
    lat['load_seconds_both'] = load_s
    lat['gpu_allocated_after_load_gb'] = round(mem_loaded, 2)
    lat['gpu_peak_allocated_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    gate('L7 latency and memory recorded', True, **lat)

    # L8 float32 research reproduction: R3 fp32 reference, layer 12, 16k/82, first 8 evaluation documents
    import csv
    from huggingface_hub import hf_hub_download
    ps = gm.ps
    cfg = json.loads((lv.M6 / 'preregistration.json').read_text())
    man = [r for r in csv.DictReader(open(lv.M6 / 'sample_manifest.csv')) if r['set'] == 'eval'][:8]
    ref_csv = REPO / 'results/gemma2_pile/r3_gemma_scope_ladder/fp32_reference/per_doc_metrics.csv'
    ref = {r['rank']: r for r in csv.DictReader(open(ref_csv)) if r['condition'] == 'sae_splice' and r['sae_id'] == gm.identity['sae_id']}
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

    critical = ['L1 checkpoint identities', 'L2 live equals verified recordings', 'L3 independent recomputation (arbitrary prompts)',
                'L4 every non-BOS position replaced, BOS untouched', 'L5 repeated requests bit-identical', 'L6 input handling',
                'L8 float32 reproduction of the R3 fp32 reference']
    report = {'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'live_code_hash': code_hash,
              'passed': all(GATES[c]['pass'] for c in critical), 'critical_gates': critical,
              'environment': {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)},
              'gates': GATES, 'arbitrary_prompt_results': RESULTS}
    lv.LIVE_REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    print(f"\n{'PASSED' if report['passed'] else 'FAILED'}: wrote {lv.LIVE_REPORT.relative_to(REPO)}")
    sys.exit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
