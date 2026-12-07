"""Verification gates R0-R5 for the decoding options (splice_lab/backend/generation.py).

Writes data/decoding_verification.json; /api/generate needs it (and the G1-G8 report) for the current gen_code_hash().
Plan, prompts and tolerances: splice_lab/PROGRESS.md, "Decoding study" (written before implementation).
Run from the repository root (CUDA), with the API stopped:
    source splice_lab/.env; export SPLICE_LAB_ARTIFACT_ROOT HF_HUB_OFFLINE=1
    $SPLICE_LAB_VENV/bin/python splice_lab/scripts/verify_decoding.py
Refuses to overwrite an existing report.
"""
from __future__ import annotations

import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import json  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from splice_lab.backend import generation as g  # noqa: E402
from splice_lab.backend import live as lv  # noqa: E402

REPO = lv.REPO
G_PROMPTS = json.loads((REPO / 'splice_lab/data/generation_verification_v2.json').read_text())
STUDY_PROMPTS = [
    'The cat sat on the', 'Water freezes at zero degrees', 'The first president of the United States was George',
    'Romeo and Juliet was written by William', 'The capital of France is Paris, and the capital of Germany is',
    'In a statement released on Monday, the company said that', 'Once upon a time, in a small village by the sea,',
    'The main advantages of renewable energy are',
]
CONFIGS = {
    'greedy': g.Decoding(),
    'greedy_rep1.2': g.Decoding(repetition_penalty=1.2),
    'temp0.7': g.Decoding('sample', temperature=0.7),
    'topk40': g.Decoding('sample', top_k=40),
    'topp0.9': g.Decoding('sample', top_p=0.9),
    'topp0.9_temp0.7': g.Decoding('sample', temperature=0.7, top_p=0.9),
    'topp0.9_temp0.7_rep1.2': g.Decoding('sample', temperature=0.7, top_p=0.9, repetition_penalty=1.2),
}
MARGIN = {'gpt2': 1e-4, 'gemma': 1e-3}
GATES = {}
LOCK = threading.Lock()


def gate(name, ok, **detail):
    GATES[name] = {'pass': bool(ok), **detail}
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {json.dumps(detail, ensure_ascii=False)[:400]}", flush=True)


def streams(ad, plan, **kw):
    return {s.name: s for s in list(g.run(ad, plan, LOCK, **kw))[-1][1]['streams']}


def hf_processed(logits, history, d):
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
    t = torch.tensor([history], device=logits.device)
    return LogitsProcessorList(procs)(t, logits[None].clone())[0]


class Reference:
    """Hugging Face ``generate`` for the original model: GPT-2 via HF ``gpt2`` (the weights TransformerLens loads),
    Gemma via the same HF model object the playground uses."""

    def __init__(self, L):
        from transformers import GPT2LMHeadModel
        self.gpt2 = GPT2LMHeadModel.from_pretrained('gpt2').to('cuda').eval()
        self.gemma = L.models['gemma'].model
        self.eos = {'gpt2': 50256, 'gemma': L.models['gemma'].tok.eos_token_id}

    def model(self, key):
        return self.gpt2 if key == 'gpt2' else self.gemma

    @torch.inference_mode()
    def generate(self, key, ids, budget, rep=1.0):
        t = torch.tensor([ids], device='cuda')
        out = self.model(key).generate(input_ids=t, attention_mask=torch.ones_like(t), do_sample=False,
                                       max_new_tokens=budget, min_new_tokens=0, repetition_penalty=rep,
                                       eos_token_id=self.eos[key], pad_token_id=self.eos[key], num_beams=1,
                                       top_k=None, top_p=None, temperature=None)
        return out[0, len(ids):].tolist()

    @torch.inference_mode()
    def margin(self, key, ids, rep=1.0):
        """Top-2 margin of the (penalised) next-token scores after ``ids`` (log-softmax of HF logits)."""
        t = torch.tensor([ids], device='cuda')
        logits = self.model(key)(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False).logits[0, -1].float()
        if rep != 1.0:
            logits = hf_processed(logits, ids, g.Decoding(repetition_penalty=rep))
        v = logits.log_softmax(-1).topk(2).values
        return float(v[0] - v[1])


def compare_reference(key, ref, ids, ours, theirs, rep=1.0):
    j = 0
    while j < min(len(ours), len(theirs)) and ours[j] == theirs[j]:
        j += 1
    if j == len(ours) == len(theirs):
        return {'identical': True, 'n': len(ours), 'ok': True}
    m = ref.margin(key, ids + ours[:j], rep)
    return {'identical': False, 'n': len(ours), 'n_ref': len(theirs), 'first_difference': j, 'ref_margin': m,
            'ok': m <= MARGIN[key]}


def main():
    if g.DEC_REPORT.exists():
        sys.exit(f'{g.DEC_REPORT.relative_to(REPO)} exists; move it aside to re-verify')
    L = lv.Live()
    L.load()
    if any(s != 'ready' for s in L.status.values()):
        sys.exit(f'models not ready: {L.errors}')
    ads = {k: g.ADAPTERS[k](L.models[k]) for k in ('gpt2', 'gemma')}
    ident = {'identity': lambda v: v.clone()}

    # R0 greedy unchanged against the run-2 report of gates G1-G8 (same prompts, same streams incl. identity)
    r0 = []
    for name, res in G_PROMPTS['prompt_results'].items():
        key, pi = name.split('/p')
        plan = g.prepare(L.models[key], key, G_PROMPTS['prompts'][int(pi)], G_PROMPTS['requested'])
        got = {n: s.text for n, s in streams(ads[key], plan, extra_fns=ident).items()}
        r0.append({'run': name, 'ok': got == res['texts'], 'differs': [n for n in got if got[n] != res['texts'].get(n)]})
        print(name, r0[-1]['ok'], flush=True)
    gate('R0 greedy outputs unchanged (run-2 report)', all(r['ok'] for r in r0), rows=r0)

    ref = Reference(L)
    # R1 / R5 original model = Hugging Face generate (greedy; greedy + repetition penalty 1.2)
    for gname, rep in (('R1 original greedy = HF generate', 1.0), ('R5 greedy + repetition penalty 1.2 = HF generate', 1.2)):
        rows = []
        for key, ad in ads.items():
            for text in STUDY_PROMPTS:
                plan = g.prepare(L.models[key], key, text, 128, g.Decoding(repetition_penalty=rep))
                ours = streams(ad, plan, archs=[])['original'].ids
                theirs = ref.generate(key, plan.ids, plan.budget, rep)
                rows.append({'model': key, 'prompt': text, **compare_reference(key, ref, plan.ids, ours, theirs, rep)})
                print(gname[:2], key, rows[-1]['identical'], flush=True)
        gate(gname, all(r['ok'] for r in rows), identical=sum(r['identical'] for r in rows), n=len(rows),
             tokens=sum(r['n'] for r in rows), rows=rows)

    # R6 (added after run 1, Deviation 2): GPT-2 logits + offset = HF raw logits
    r6 = []
    for text in STUDY_PROMPTS:
        plan = g.prepare(L.models['gpt2'], 'gpt2', text, 64)
        tl = ads['gpt2'].forward(plan.ids, ads['gpt2'].new_cache(), None, prefill=True) + ads['gpt2'].last_offset
        t = torch.tensor([plan.ids], device='cuda')
        with torch.inference_mode():
            hf = ref.gpt2(input_ids=t).logits[0, -1].float()
        r6.append({'prompt': text, 'max_abs_diff': float((tl - hf).abs().max()), 'ok': float((tl - hf).abs().max()) <= 1e-3})
    gate('R6 GPT-2 logits + offset = HF raw logits (Deviation 2)', all(r['ok'] for r in r6), rows=r6)

    # R2 processed distributions = HF processors on real logits, every study configuration
    r2 = []
    for key, ad in ads.items():
        for text in STUDY_PROMPTS[:4]:
            plan = g.prepare(L.models[key], key, text, 64)
            logits = ad.forward(plan.ids, ad.new_cache(), None, prefill=True) + getattr(ad, 'last_offset', 0.0)
            hist = plan.ids + [int(logits.argmax())] * 3                # includes a repeated id
            for cname, d in CONFIGS.items():
                ours, theirs = g.process(logits, hist, d), hf_processed(logits, hist, d)
                same = torch.equal(torch.isfinite(ours), torch.isfinite(theirs))
                dp = float((ours.double().softmax(-1) - theirs.double().softmax(-1)).abs().max())
                r2.append({'model': key, 'prompt': text, 'config': cname, 'same_support': same,
                           'support': int(torch.isfinite(ours).sum()), 'max_abs_dp': dp, 'ok': same and dp <= 1e-6})
    gate('R2 processed distribution = HF logits processors', all(r['ok'] for r in r2),
         max_abs_dp=max(r['max_abs_dp'] for r in r2), n=len(r2), rows=r2)

    # R3 reproducible and seed-dependent; R4 identity stream = original under sampling
    r3, r4 = [], []
    for key, ad in ads.items():
        differs = 0
        for text in STUDY_PROMPTS[:4]:
            d0 = g.Decoding('sample', temperature=0.7, top_p=0.9, seed=0)
            p0 = g.prepare(L.models[key], key, text, 64, d0)
            a = {n: s.ids for n, s in streams(ad, p0, extra_fns=ident).items()}
            b = {n: s.ids for n, s in streams(ad, p0, extra_fns=ident).items()}
            c = {n: s.ids for n, s in streams(ad, g.prepare(L.models[key], key, text, 64,
                                                            g.Decoding('sample', temperature=0.7, top_p=0.9, seed=1))).items()}
            differs += a['original'] != c['original']
            r3.append({'model': key, 'prompt': text, 'repeat_identical': a == b, 'ok': a == b})
            for cname in ('topp0.9_temp0.7_rep1.2', 'topk40'):
                p = g.prepare(L.models[key], key, text, 64, CONFIGS[cname])
                s_ = streams(ad, p, extra_fns=ident)
                r4.append({'model': key, 'prompt': text, 'config': cname, 'ok': s_['identity'].ids == s_['original'].ids})
        r3.append({'model': key, 'seed_0_vs_1_differs_on': differs, 'ok': differs >= 1})
    gate('R3 sampling reproducible and seed-dependent', all(r['ok'] for r in r3), rows=r3)
    gate('R4 identity stream = original under sampling', all(r['ok'] for r in r4), rows=r4)

    report = {'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'gen_code_hash': g.gen_code_hash(),
              'passed': all(v['pass'] for v in GATES.values()), 'configs': {k: v.as_dict() for k, v in CONFIGS.items()},
              'prompts': STUDY_PROMPTS, 'environment': {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)},
              'gates': GATES}
    g.DEC_REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    print(f"\n{'PASSED' if report['passed'] else 'FAILED'}: wrote {g.DEC_REPORT.relative_to(REPO)}")
    sys.exit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
