"""Build splice_lab/data/examples.json: GPT-2 next-token predictions without and with the SAE reconstruction.

Every example is computed twice and must agree before it is written:
  1. the verified research path, ``SpliceService.splice`` (TransformerLens; the research ``Splicer``; the computation
     verified against Phase 0 by ``verify.py``), refused unless ``verification_report.json`` matches the code hash;
  2. an independent path: Hugging Face ``GPT2LMHeadModel``, a hand-written SAE forward pass from the checkpoint state
     dict, and fp64 log-softmax over the full vocabulary.
The SAE replaces the layer-8 residual stream at every non-BOS position (as in the research splicing evaluation).

Checkpoint and prompts are fixed below, before running; every prompt is written out, preserved or not.

Run from the repository root with the Splice Lab venv:
    source splice_lab/.env; export SPLICE_LAB_ARTIFACT_ROOT
    $SPLICE_LAB_VENV/bin/python splice_lab/scripts/build_examples.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from splice_lab.backend.service import SpliceService, sha256_file, verification_status  # noqa: E402

SAE_ID = 'L8/base/topk/s42'
TOP = 5
TOL_P = 1e-4                  # max |p_service - p_independent| for every displayed probability
TOL_KL = 1e-4                 # final-position KL agreement (nats)
REFERENCE = 'results/openwebtext/spliced_evaluation/per_run.csv'
OUT = REPO / 'splice_lab/data/examples.json'

PROMPTS = [
    'The capital of France is Paris, and the capital of Germany is',
    'The Eiffel Tower is located in the city of',
    'Water freezes at zero degrees',
    'She opened the door and walked into the',
    'The opposite of hot is',
    'Monday, Tuesday, Wednesday,',
    'The sun rises in the',
    'The first president of the United States was George',
    'One, two, three, four,',
    'The cat sat on the',
    'In 1969, Neil Armstrong became the first person to walk on the',
    'Thank you very much for your',
]


def sae_forward(sd, arch, k, x):
    """Independent re-implementation of scripts/openwebtext/03_training_sae.py SAE.forward (ReLU / TopK)."""
    pre = (x - sd['output_bias']) @ sd['encoder.weight'].T + sd['encoder.bias']
    if arch == 'topk':
        v, i = F.relu(pre).topk(k, -1)
        z = torch.zeros_like(pre).scatter(-1, i, v)
    elif arch == 'relu':
        z = F.relu(pre)
    else:
        raise ValueError(f'independent check not implemented for {arch}')
    return z @ sd['decoder.weight'].T + sd['output_bias']


class Independent:
    def __init__(self, device):
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast
        self.tok = GPT2TokenizerFast.from_pretrained('gpt2')
        self.model = GPT2LMHeadModel.from_pretrained('gpt2').to(device).eval()
        self.device = device

    @torch.no_grad()
    def logprobs(self, text, layer=None, sd=None, arch=None, k=None):
        ids = torch.tensor([[self.tok.bos_token_id] + self.tok.encode(text)], device=self.device)
        handle = None
        if layer is not None:
            def pre_hook(_mod, args, kwargs):
                h = args[0] if args else kwargs['hidden_states']
                # TransformerLens (centre_writing_weights) residual = HF residual minus its per-token mean.
                mu = h.mean(-1, keepdim=True)
                new = h.clone()
                new[:, 1:] = sae_forward(sd, arch, k, (h - mu)[:, 1:]) + mu[:, 1:]       # all non-BOS positions
                if args:
                    return (new,) + tuple(args[1:]), kwargs
                kwargs['hidden_states'] = new
                return args, kwargs
            handle = self.model.transformer.h[layer].register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            return self.model(ids).logits[0, -1].double().log_softmax(-1)
        finally:
            if handle:
                handle.remove()


def top_list(p, tok, n=TOP):
    v, i = p.topk(n)
    return [{'token': tok.decode([int(t)]), 'token_id': int(t), 'p': float(x)} for x, t in zip(v, i)]


def reference_row(sha):
    rows = [r for r in csv.DictReader(open(REPO / REFERENCE))
            if r['checkpoint_sha256'] == sha and r['intervention'] == 'sae_reconstruction']
    if len(rows) != 1:
        raise SystemExit(f'expected one reference row for {sha}, found {len(rows)}')
    r = rows[0]
    return {'top1_agreement': float(r['owt__top1_agreement']), 'kl_mean': float(r['owt__kl_mean']),
            'delta_ce': float(r['owt__delta_ce']), 'n_predictions': int(r['owt__n_predictions']),
            'explained_variance': float(r['owt_val_recon__explained_variance']), 'l0': float(r['owt_val_recon__l0']),
            'ev': 'validation', 'src': REFERENCE, 'src_sha256': sha256_file(REPO / REFERENCE)}


def main():
    if OUT.exists():
        raise SystemExit(f'{OUT} exists; refusing to overwrite (move it aside to rebuild)')
    svc = SpliceService()
    verified, info = verification_status(svc.code_hash)
    if not verified:
        raise SystemExit(f'backend not verified: {info}')
    e = svc.catalog[SAE_ID]
    path = svc.root / e['path']
    if sha256_file(path) != e['sha256']:
        raise SystemExit('checkpoint SHA-256 does not match the registry')
    ck = torch.load(path, map_location=svc.device, weights_only=False)
    sd, k = ck['model_state_dict'], int((ck.get('config') or {}).get('target_l0', 128))
    ind = Independent(svc.device)
    tok = svc.model.tokenizer

    examples, worst_p, worst_kl = [], 0.0, 0.0
    for text in PROMPTS:
        r = svc.splice(text, SAE_ID, 'all_non_bos', n_random=1, top_k=TOP)
        if r['controls']['identity_max_abs_logprob_diff'] != 0.0:
            raise SystemExit(f'identity control not exact for {text!r}')
        # service output: union of both top-k sets with p_original and p_sae for every token in it
        u = r['final']['top']
        orig = sorted(u, key=lambda t: -t['p_original'])[:TOP]
        sae = sorted(u, key=lambda t: -t['p_sae'])[:TOP]
        # independent recomputation
        lo, ls = ind.logprobs(text), ind.logprobs(text, e['layer'], sd, e['architecture'], k)
        po, ps = lo.exp(), ls.exp()
        io, is_ = top_list(po, tok), top_list(ps, tok)
        if [t['token_id'] for t in orig] != [t['token_id'] for t in io] or [t['token_id'] for t in sae] != [t['token_id'] for t in is_]:
            raise SystemExit(f'top-{TOP} token mismatch for {text!r}')
        dp = max([abs(a['p_original'] - b['p']) for a, b in zip(orig, io)] + [abs(a['p_sae'] - b['p']) for a, b in zip(sae, is_)])
        kl_ind = float((po * (lo - ls)).sum())
        dkl = abs(kl_ind - r['final']['kl_sae'])
        if dp > TOL_P or dkl > TOL_KL:
            raise SystemExit(f'independent check failed for {text!r}: max |dp| {dp:.2e}, |dKL| {dkl:.2e}')
        worst_p, worst_kl = max(worst_p, dp), max(worst_kl, dkl)
        examples.append({
            'prompt': text,
            'without_sae': [{'token': t['token'], 'p': t['p_original']} for t in orig],
            'with_sae': [{'token': t['token'], 'p': t['p_sae']} for t in sae],
            'same_top_token': orig[0]['token_id'] == sae[0]['token_id'],
            'kl_final': r['final']['kl_sae'],
            'n_tokens': r['n_tokens'],
        })
        print(f"{'same   ' if examples[-1]['same_top_token'] else 'CHANGED'} {text!r}: "
              f"{orig[0]['token']!r} {orig[0]['p_original']:.3f} -> {sae[0]['token']!r} {sae[0]['p_sae']:.3f}  (|dp| {dp:.1e})")

    rep = json.loads((REPO / 'splice_lab/data/verification_report.json').read_text())
    out = {
        'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'model': 'GPT-2 Small', 'hook': f"blocks.{e['layer']}.hook_resid_pre",
        'sae': {'id': SAE_ID, 'layer': e['layer'], 'architecture': e['architecture'], 'seed': e['seed'],
                'width': e['d_sae'], 'k': k, 'checkpoint': e['path'], 'sha256': e['sha256'],
                'registry_status': e['registry_status']},
        'replacement': 'SAE reconstruction replaces the residual stream at every token position except BOS',
        'reference': reference_row(e['sha256']),
        'check': {'independent_path': 'Hugging Face GPT2LMHeadModel + hand-written SAE forward + fp64 softmax',
                  'max_abs_prob_diff': worst_p, 'max_abs_kl_diff': worst_kl, 'tolerance_prob': TOL_P,
                  'tolerance_kl': TOL_KL, 'identity_control': 'exactly 0 for every prompt'},
        'verification': {'code_hash': svc.code_hash, 'report_generated_utc': rep['generated_utc'],
                         'report_sha256': sha256_file(REPO / 'splice_lab/data/verification_report.json'),
                         'build_script_sha256': sha256_file(Path(__file__))},
        'examples': examples,
    }
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
    n_same = sum(x['same_top_token'] for x in examples)
    print(f'wrote {OUT.relative_to(REPO)}: {n_same}/{len(examples)} same top token; '
          f'max |dp| {worst_p:.1e}, max |dKL| {worst_kl:.1e}')


if __name__ == '__main__':
    main()
