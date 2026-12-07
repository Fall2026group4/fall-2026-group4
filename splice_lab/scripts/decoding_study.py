"""Decoding study: compare decoding configurations on a fixed prompt set and choose the page's default by the rule
fixed in splice_lab/PROGRESS.md ("Decoding study"), written before any sampled output was seen.

Writes data/decoding_study.json (every configuration x prompt x seed x model, all streams, nothing dropped) and
data/decoding_presets.json (greedy + the selected default). Needs both verification reports (G1-G8 and R0-R5) for the
current code. Refuses to overwrite. Run from the repository root (CUDA), with the API stopped:
    source splice_lab/.env; export SPLICE_LAB_ARTIFACT_ROOT HF_HUB_OFFLINE=1
    $SPLICE_LAB_VENV/bin/python splice_lab/scripts/decoding_study.py
"""
from __future__ import annotations

import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import json  # noqa: E402
import statistics as st  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from splice_lab.backend import generation as g  # noqa: E402
from splice_lab.backend import live as lv  # noqa: E402
from splice_lab.scripts.verify_decoding import CONFIGS, STUDY_PROMPTS  # noqa: E402

REPO = lv.REPO
OUT = REPO / 'splice_lab/data/decoding_study.json'
SEEDS = (0, 1, 2)
REQUESTED = 128
LOCK = threading.Lock()
LABELS = {
    'greedy': 'Greedy', 'greedy_rep1.2': 'Greedy + repetition penalty 1.2', 'temp0.7': 'Temperature 0.7',
    'topk40': 'Top-k 40', 'topp0.9': 'Top-p 0.9', 'topp0.9_temp0.7': 'Top-p 0.9, temperature 0.7',
    'topp0.9_temp0.7_rep1.2': 'Top-p 0.9, temperature 0.7, repetition penalty 1.2',
}


def distinct2(ids):
    bi = list(zip(ids, ids[1:]))
    return len(set(bi)) / len(bi) if bi else None


class Scorer:
    """NLL (nats/token) of a continuation given its prompt, under a model without any SAE."""

    def __init__(self, L):
        self.gpt2 = L.models['gpt2'].model                         # TransformerLens HookedTransformer
        self.gpt2_tok = self.gpt2.tokenizer
        self.gemma = L.models['gemma'].model
        self.gemma_tok = L.models['gemma'].tok

    @torch.inference_mode()
    def nll(self, scorer, prompt, cont):
        if not cont.strip():
            return None
        if scorer == 'gpt2':
            tok, bos = self.gpt2_tok, self.gpt2_tok.bos_token_id
        else:
            tok, bos = self.gemma_tok, self.gemma_tok.bos_token_id
        p = [bos] + tok.encode(prompt, add_special_tokens=False)
        c = tok.encode(cont, add_special_tokens=False)
        t = torch.tensor([p + c], device='cuda')
        if scorer == 'gpt2':
            logits = self.gpt2(t)[0]
        else:
            logits = self.gemma(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False).logits[0]
        lp = logits[len(p) - 1:-1].float().log_softmax(-1)
        return float(-lp.gather(1, torch.tensor(c, device='cuda')[:, None]).mean())


def main():
    for path in (OUT, g.PRESETS_FILE):
        if path.exists():
            sys.exit(f'{path.relative_to(REPO)} exists; move it aside to re-run')
    h = g.gen_code_hash()
    for path in (g.GEN_REPORT, g.DEC_REPORT):
        rep = json.loads(path.read_text())
        if not rep.get('passed') or rep.get('gen_code_hash') != h:
            sys.exit(f'{path.name} has not passed for this code')
    L = lv.Live()
    L.load()
    ads = {k: g.ADAPTERS[k](L.models[k]) for k in ('gpt2', 'gemma')}
    sc = Scorer(L)
    other = {'gpt2': 'gemma', 'gemma': 'gpt2'}
    runs = []
    t_all = time.perf_counter()
    for key, ad in ads.items():
        torch.cuda.reset_peak_memory_stats()
        for cname, base in CONFIGS.items():
            seeds = SEEDS if base.method == 'sample' else (0,)
            for seed in seeds:
                d = g.Decoding(**{**base.as_dict(), 'seed': seed})
                for text in STUDY_PROMPTS:
                    plan = g.prepare(L.models[key], key, text, REQUESTED, d)
                    ev = list(g.run(ad, plan, LOCK))
                    res = g.summary(ad, plan, ev[-1][1], LOCK)
                    sids = {s.name: s.ids for s in ev[-1][1]['streams']}
                    for name, s in res['streams'].items():
                        s['distinct_2'] = distinct2(sids[name])
                        s[f'nll_by_{other[key]}'] = sc.nll(other[key], text, s['text'])
                    runs.append({'model': key, 'config': cname, 'seed': seed, 'prompt': text, 'result': res})
                    o = res['streams']['original']
                    print(f"{key} {cname} s{seed} rep4={o['repeated_4gram_rate']} nll={o[f'nll_by_{other[key]}']} "
                          f"{res['timing']['ms_per_token']}ms | {text[:30]}", flush=True)
        runs.append({'model': key, 'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2)})

    # reproducibility: repeat one sampled run per model, bit-identical ids expected
    repro = []
    for key, ad in ads.items():
        d = g.Decoding(**{**CONFIGS['topp0.9_temp0.7'].as_dict(), 'seed': 1})
        plan = g.prepare(L.models[key], key, STUDY_PROMPTS[5], REQUESTED, d)
        a = {s.name: s.ids for s in list(g.run(ad, plan, LOCK))[-1][1]['streams']}
        b = {s.name: s.ids for s in list(g.run(ad, plan, LOCK))[-1][1]['streams']}
        repro.append({'model': key, 'identical': a == b})

    # aggregate (original-model streams drive the selection; SAE streams reported alongside)
    agg = {}
    for key in ads:
        for cname in CONFIGS:
            rs = [r for r in runs if r.get('config') == cname and r['model'] == key]
            def mean(stream, f, rs=rs):
                v = [f(r['result']['streams'][stream]) if stream in r['result']['streams'] else None for r in rs]
                v = [x for x in v if x is not None]
                return st.mean(v) if v else None
            streams = list(rs[0]['result']['streams'])
            agg.setdefault(cname, {})[key] = {
                s: {'repeated_4gram_rate': mean(s, lambda x: x['repeated_4gram_rate']),
                    'distinct_2': mean(s, lambda x: x['distinct_2']),
                    f'nll_by_{other[key]}': mean(s, lambda x: x[f'nll_by_{other[key]}']),
                    'n_generated': mean(s, lambda x: x['n_generated'])} for s in streams}
            agg[cname][key]['ms_per_token'] = st.mean(r['result']['timing']['ms_per_token'] for r in rs)
            agg[cname][key]['teacher_forced'] = {
                a: {m: st.mean(r['result']['teacher_forced'][a][m] for r in rs) for m in ('kl', 'top1_agreement', 'nll_increase')}
                for a in rs[0]['result']['teacher_forced']}

    # selection rule (pre-registered): rank 4 numbers across configs, lowest mean rank among sampling configs
    crit = [('gpt2', 'repeated_4gram_rate'), ('gpt2', 'nll_by_gemma'), ('gemma', 'repeated_4gram_rate'), ('gemma', 'nll_by_gpt2')]
    ranks = {c: [] for c in CONFIGS}
    for key, metric in crit:
        vals = sorted(CONFIGS, key=lambda c: agg[c][key]['original'][metric])
        for i, c in enumerate(vals):
            ranks[c].append(i + 1)
    mean_rank = {c: st.mean(r) for c, r in ranks.items()}
    sampling = [c for c in CONFIGS if CONFIGS[c].method == 'sample']
    best = min(sampling, key=lambda c: (mean_rank[c], CONFIGS[c].temperature))

    out = {'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'gen_code_hash': h,
           'requested': REQUESTED, 'seeds': SEEDS, 'prompts': STUDY_PROMPTS,
           'configs': {c: d.as_dict() for c, d in CONFIGS.items()},
           'selection': {'criteria': crit, 'ranks': ranks, 'mean_rank': mean_rank, 'selected': best,
                         'rule': 'lowest mean rank among sampling configurations; ties to lower temperature; '
                                 'original-model streams only'},
           'aggregate': agg, 'reproducibility': repro, 'seconds': round(time.perf_counter() - t_all, 1), 'runs': runs}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
    presets = {'greedy': {'label': 'Greedy', **g.GREEDY.as_dict()},
               'sample': {'label': LABELS[best], **CONFIGS[best].as_dict()}}
    g.PRESETS_FILE.write_text(json.dumps({'generated_utc': out['generated_utc'], 'source': 'decoding_study.json',
                                          'default': 'sample', 'presets': presets}, indent=1) + '\n')
    print('mean ranks', mean_rank, '\nselected', best, '\nreproducible', repro)


if __name__ == '__main__':
    main()
