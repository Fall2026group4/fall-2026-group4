"""Build the demo data: next-token predictions without and with the SAE, for GPT-2 Small and Gemma-2-2B.

Writes splice_lab/data/demo_gpt2.json and splice_lab/data/demo_gemma.json (refuses to overwrite). Every value is computed
with the research implementation and recomputed by an independent path; the build stops on any disagreement.

GPT-2 Small, blocks.8.hook_resid_pre, in-house TopK SAE L8/base/topk/s42
  research path     splice_lab SpliceService (TransformerLens + scripts/shared/spliced_reconstruction_evaluation.py),
                    refused unless verification_report.json (gates G1-G17, incl. Phase-0 reproduction) matches the code
  independent path  Hugging Face GPT2LMHeadModel, hand-written SAE forward, fp64 softmax          tolerance 1e-4
Gemma-2-2B (bf16), layer-12 resid_post, Gemma Scope layer_12/width_16k/average_l0_82 (the M6 pre-registered SAE)
  research path     M6 code: pinned model/SAE revisions from the M6 pre-registration, pile_splicing.JumpReLUSAE and
                    LayerSplice, strict determinism; params.npz SHA-256 must equal M6 gates.json V5
  reproduction gate the same code recomputes per-document sae_splice dCE / KL / top-1 for the first 64 evaluation
                    documents of the committed Pile sample; R3's pre-registered precision test (mean paired difference,
                    95 % bootstrap CI inside +-0.005) against both M6 (Tesla T4 bf16) and the R3 fp32 reference
  checks            hook output == hidden_states[13] (M6 V2); identity splice leaves logits bit-identical
  independent path  forward pre-hook on layer 13 (same tensor, other route), hand-written JumpReLU from the raw npz
                    tolerance 1e-3 (bf16 model)
In both models the SAE reconstruction replaces every non-BOS position, as in the research evaluations.

Run from the repository root (CUDA):
    source splice_lab/.env; export SPLICE_LAB_ARTIFACT_ROOT
    $SPLICE_LAB_VENV/bin/python splice_lab/scripts/build_demo_data.py [--model gpt2|gemma|all]
"""
from __future__ import annotations

import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')     # as M6 (A3); must precede CUDA initialisation

import argparse  # noqa: E402
import csv  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
DATA = REPO / 'splice_lab/data'
TOP = 5

# Fixed before running; identical for both models; every result is written out.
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
    'The largest planet in our solar system is',
    'Romeo and Juliet was written by William',
    'The chemical symbol for gold is',
    'To make a cake you need flour, sugar and',
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def top_tokens(p: torch.Tensor, decode, n=TOP):
    v, i = p.topk(n)
    return [{'token': decode(int(t)), 'token_id': int(t), 'p': float(x)} for x, t in zip(v, i)]


def compare(name, research, independent, tol):
    """Same top-n token ids in the same order, and probabilities within tol. Returns max |dp|."""
    if [t['token_id'] for t in research] != [t['token_id'] for t in independent]:
        raise SystemExit(f'{name}: top-{TOP} tokens differ between research and independent path')
    dp = max(abs(a['p'] - b['p']) for a, b in zip(research, independent))
    if dp > tol:
        raise SystemExit(f'{name}: max |dp| {dp:.2e} > {tol}')
    return dp


def example(prompt, orig, sae, kl, p_without, p_with):
    """p_without / p_with: token id -> probability for every token in either top-5 list (research path)."""
    ids = list(dict.fromkeys([t['token_id'] for t in orig] + [t['token_id'] for t in sae]))
    name = {t['token_id']: t['token'] for t in orig + sae}
    union = sorted(({'token': name[i], 'token_id': i, 'p_without': p_without[i], 'p_with': p_with[i]} for i in ids),
                   key=lambda t: -t['p_without'])
    return {'prompt': prompt,
            'without_sae': [{'token': t['token'], 'p': t['p']} for t in orig],
            'with_sae': [{'token': t['token'], 'p': t['p']} for t in sae],
            'union': union,
            'same_top_token': orig[0]['token_id'] == sae[0]['token_id'], 'kl_final': kl}


def check_union(name, e, p_without_ind, p_with_ind, tol):
    """Both probabilities of every union token must match the independent path. Strips token ids. Returns max |dp|."""
    dp = 0.0
    for t in e['union']:
        i = t.pop('token_id')
        dp = max(dp, abs(t['p_without'] - float(p_without_ind[i])), abs(t['p_with'] - float(p_with_ind[i])))
    if dp > tol:
        raise SystemExit(f'{name}: union probabilities differ from the independent path (max |dp| {dp:.2e} > {tol})')
    return dp


def write(path: Path, payload: dict):
    payload = {'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
               'build_script': 'splice_lab/scripts/build_demo_data.py', 'build_script_sha256': sha256(Path(__file__)),
               **payload}
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + '\n')
    n = len(payload['examples']); same = sum(e['same_top_token'] for e in payload['examples'])
    print(f'wrote {path.relative_to(REPO)}: {same}/{n} same top token, {n - same} changed', flush=True)


# ------------------------------------------------------------------------------------------------------------ GPT-2
def build_gpt2(out: Path):
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    from splice_lab.backend.service import SpliceService, verification_status
    sae_id, ref_csv = 'L8/base/topk/s42', REPO / 'results/openwebtext/spliced_evaluation/per_run.csv'
    svc = SpliceService()
    ok, info = verification_status(svc.code_hash)
    if not ok:
        raise SystemExit(f'GPT-2 splicing code not verified: {info}')
    e = svc.catalog[sae_id]
    path = svc.root / e['path']
    if sha256(path) != e['sha256']:
        raise SystemExit('GPT-2 checkpoint SHA-256 differs from the registry')
    ck = torch.load(path, map_location=svc.device, weights_only=False)
    sd, k = ck['model_state_dict'], int((ck.get('config') or {}).get('target_l0', 128))

    def sae_forward(x):                                   # scripts/openwebtext/03_training_sae.py SAE.forward, TopK
        pre = (x - sd['output_bias']) @ sd['encoder.weight'].T + sd['encoder.bias']
        v, i = F.relu(pre).topk(k, -1)
        return torch.zeros_like(pre).scatter(-1, i, v) @ sd['decoder.weight'].T + sd['output_bias']

    tok = GPT2TokenizerFast.from_pretrained('gpt2')
    hf = GPT2LMHeadModel.from_pretrained('gpt2').to(svc.device).eval()
    L = e['layer']

    @torch.no_grad()
    def independent(text, splice):
        ids = torch.tensor([[tok.bos_token_id] + tok.encode(text)], device=svc.device)
        handle = None
        if splice:
            def pre_hook(_m, args, kwargs):
                h = args[0] if args else kwargs['hidden_states']
                mu = h.mean(-1, keepdim=True)             # TransformerLens residual = HF residual - per-token mean
                new = h.clone()
                new[:, 1:] = sae_forward((h - mu)[:, 1:]) + mu[:, 1:]
                if args:
                    return (new,) + tuple(args[1:]), kwargs
                kwargs['hidden_states'] = new
                return args, kwargs
            handle = hf.transformer.h[L].register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            return hf(ids).logits[0, -1].double().log_softmax(-1)
        finally:
            if handle:
                handle.remove()

    decode = lambda i: svc.model.tokenizer.decode([i])  # noqa: E731
    examples, worst = [], 0.0
    for text in PROMPTS:
        r = svc.splice(text, sae_id, 'all_non_bos', n_random=1, top_k=TOP)
        if r['controls']['identity_max_abs_logprob_diff'] != 0.0:
            raise SystemExit(f'GPT-2 identity control not exact for {text!r}')
        u = r['final']['top']                             # union of both top-5 sets, with p_original and p_sae
        orig = [{'token': t['token'], 'token_id': t['token_id'], 'p': t['p_original']} for t in sorted(u, key=lambda t: -t['p_original'])[:TOP]]
        sae = [{'token': t['token'], 'token_id': t['token_id'], 'p': t['p_sae']} for t in sorted(u, key=lambda t: -t['p_sae'])[:TOP]]
        lo, ls = independent(text, False), independent(text, True)
        worst = max(worst, compare(f'GPT-2 {text!r} original', orig, top_tokens(lo.exp(), decode), 1e-4),
                    compare(f'GPT-2 {text!r} with SAE', sae, top_tokens(ls.exp(), decode), 1e-4))
        kl_ind = float((lo.exp() * (lo - ls)).sum())
        if abs(kl_ind - r['final']['kl_sae']) > 1e-4:
            raise SystemExit(f'GPT-2 {text!r}: final KL {r["final"]["kl_sae"]:.6f} vs independent {kl_ind:.6f}')
        examples.append(example(text, orig, sae, r['final']['kl_sae'],
                                {t['token_id']: t['p_original'] for t in u}, {t['token_id']: t['p_sae'] for t in u}))
        worst = max(worst, check_union(f'GPT-2 {text!r}', examples[-1], lo.exp(), ls.exp(), 1e-4))
        print(f"  gpt2  {'same   ' if examples[-1]['same_top_token'] else 'CHANGED'} {text!r}: {orig[0]['token']!r} -> {sae[0]['token']!r}", flush=True)

    row = [x for x in csv.DictReader(open(ref_csv)) if x['checkpoint_sha256'] == e['sha256'] and x['intervention'] == 'sae_reconstruction']
    assert len(row) == 1
    rep = json.loads((DATA / 'verification_report.json').read_text())
    write(out, {
        'model': 'GPT-2 Small', 'hook': f'blocks.{L}.hook_resid_pre',
        'sae': {'id': sae_id, 'family': 'in-house (trained on OpenWebText)', 'layer': L, 'architecture': 'topk',
                'seed': e['seed'], 'width': e['d_sae'], 'k': k, 'checkpoint': e['path'], 'sha256': e['sha256']},
        'replacement': 'every token position except BOS',
        'reference': {'top1_agreement': float(row[0]['owt__top1_agreement']), 'n_predictions': int(row[0]['owt__n_predictions']),
                      'data': 'OpenWebText validation (100 x 128 tokens)', 'ev': 'validation',
                      'src': str(ref_csv.relative_to(REPO)), 'src_sha256': sha256(ref_csv)},
        'check': {'research_path': 'SpliceService (verified: verification_report.json)',
                  'independent_path': 'HF GPT2LMHeadModel + hand-written SAE + fp64 softmax',
                  'max_abs_prob_diff': worst, 'tolerance_prob': 1e-4, 'identity_control': 'exactly 0 for every prompt',
                  'verification_code_hash': svc.code_hash, 'verification_generated_utc': rep['generated_utc']},
        'examples': examples})
    del svc, hf
    gc.collect(); torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------------------ Gemma
def build_gemma(out: Path, n_repro_docs=64):
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.evaluation import pile_splicing as ps
    exp = REPO / 'results/gemma2_pile/gemma_scope_splicing'
    cfg = json.loads((exp / 'preregistration.json').read_text())
    gates = json.loads((exp / 'gates.json').read_text())
    L, dev = 12, 'cuda'
    sae_name = cfg['sae']['ids'][str(L)]

    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False   # M6 strict determinism (A3)
    torch.use_deterministic_algorithms(True)
    tok = AutoTokenizer.from_pretrained(cfg['tokenization']['tokenizer'], revision=cfg['tokenization']['revision'])
    model = AutoModelForCausalLM.from_pretrained(cfg['model']['hf_id'], revision=cfg['model']['revision'],
                                                 dtype=torch.bfloat16, attn_implementation='eager', device_map=dev).eval()
    ps.check_pinned_commit(getattr(model.config, '_commit_hash', None), cfg['model']['revision'], 'model')
    npz = Path(hf_hub_download(repo_id=cfg['sae']['hf_repo'], filename=f'{sae_name}/params.npz', revision=cfg['sae']['hf_revision']))
    npz_sha = sha256(npz)
    if npz_sha != gates['V5']['params_npz_sha256'][sae_name]:
        raise SystemExit('Gemma Scope params.npz SHA-256 differs from M6 gate V5')
    with np.load(npz) as z:
        params = {k: z[k] for k in z.files}
    sae = ps.JumpReLUSAE(params, int(cfg['sae']['d_in']), int(cfg['sae']['d_sae']), device=dev)
    hook = ps.LayerSplice(model.model.layers[L])

    def run(ids, hidden_states=False):
        with torch.inference_mode():
            return model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=hidden_states, use_cache=False)

    # ---- reproduction gate: M6 per-document sae_splice results at layer 12
    man = list(csv.DictReader(open(exp / 'sample_manifest.csv')))
    docs = [r for r in man if r['set'] == 'eval'][:n_repro_docs]
    data = cfg['data']
    data_path = Path(hf_hub_download(repo_id=data['hf_dataset'], filename=data['file'], repo_type='dataset', revision=data['revision']))
    texts = ps.load_lines(data_path, [int(d['line_index']) for d in docs])
    # References: M6 (Tesla T4, emulated bf16) and the R3 fp32 reference (exact arithmetic, first 64 documents).
    # This machine is an A10G (native bf16), so bit-identical reproduction is not expected. Criterion = R3's
    # pre-registered bf16 precision margin: per-prediction ΔCE, KL and top-1 rate within ±0.005 of BOTH references.
    fp32_csv = REPO / 'results/gemma2_pile/r3_gemma_scope_ladder/fp32_reference/per_doc_metrics.csv'
    refs = {'m6_t4_bf16': {(r['rank'], r['condition']): r for r in csv.DictReader(open(exp / 'per_doc_metrics.csv')) if r['layer'] == str(L)},
            'r3_fp32': {(r['rank'], r['condition']): r for r in csv.DictReader(open(fp32_csv)) if r['layer'] == str(L)
                        and r['condition'] in ('sae_splice', 'original') and r['sae_id'] in ('', sae_name)}}
    MARGIN = 0.005
    repro = []
    for d in docs:
        text = texts[int(d['line_index'])]['text']
        ids_l, _ = ps.truncate_with_bos(tok.encode(text, add_special_tokens=False), tok.bos_token_id,
                                        int(cfg['tokenization']['max_tokens_including_bos']))
        if ps.sha256_token_ids(ids_l) != d['token_ids_sha256']:
            raise SystemExit(f'Gemma reproduction: token hash mismatch for document rank {d["rank"]}')
        ids = torch.tensor([ids_l], device=dev)
        am = torch.ones_like(ids)
        smask, pmask = ps.splice_mask(am), ps.prediction_mask(am)
        hook.set(None)
        o = run(ids, hidden_states=True)
        if not torch.equal(hook.captured, o.hidden_states[L + 1]):
            raise SystemExit('Gemma: hook output != hidden_states[L + 1] (M6 gate V2)')
        logits_o = o.logits
        del o
        hook.set(lambda h: sae(h.float())[0], smask)
        logits_s = run(ids).logits
        hook.set(None)
        got = ps.behaviour_sums(logits_o, logits_s, ids, pmask)
        n = got['n_pred']
        ours = {'delta_ce': (got['ce_new_sum'] - got['ce_orig_sum']) / n, 'kl': got['kl_sum'] / n, 'top1': got['top1_agree'] / n,
                'ce_original': got['ce_orig_sum'] / n}
        row = {'rank': int(d['rank']), 'n_pred': n, 'this_run_a10g_bf16': ours}
        for name, R in refs.items():
            w = R[(d['rank'], 'sae_splice')]
            if int(w['n_pred']) != n:
                raise SystemExit(f'Gemma reproduction: n_pred differs from {name}')
            theirs = {'delta_ce': (float(w['ce_new_sum']) - float(w['ce_orig_sum'])) / n, 'kl': float(w['kl_sum']) / n,
                      'top1': int(w['top1_agree']) / n, 'ce_original': float(w['ce_orig_sum']) / n}
            row[name] = theirs
            row[f'diff_vs_{name}'] = {k: ours[k] - theirs[k] for k in theirs}
        repro.append(row)
    # R3 Q0/Q0b procedure: mean paired difference over documents, 95 % bootstrap CI (1,000 resamples, seed 0) must lie
    # inside ±0.005 for dCE, KL and top-1, against both references. Fixed before the 64-document results were seen.
    idx = ps.bootstrap_indices(len(repro), 1000, 0)
    gate = {}
    for name in refs:
        for k in ('delta_ce', 'kl', 'top1', 'ce_original'):
            v = np.array([r[f'diff_vs_{name}'][k] for r in repro])
            lo, hi = ps.bootstrap_ci(lambda rows, v=v: float(v[rows].mean()), idx)
            within = bool(-MARGIN < lo and hi < MARGIN)
            # top-1 vs fp32 is descriptive: R3 Q0b found M6's own T4 run BEYOND this margin (deviation 3, PROGRESS.md)
            required = k != 'ce_original' and not (name == 'r3_fp32' and k == 'top1')
            gate[f'{name}:{k}'] = {'mean_diff': float(v.mean()), 'ci95': [lo, hi], 'mean_abs_diff': float(np.abs(v).mean()),
                                   'within_margin': within, 'required': required}
            print(f"  gemma reproduction vs {name:10} {k:11} mean diff {v.mean():+.5f}  CI [{lo:+.5f}, {hi:+.5f}]  "
                  f"{'WITHIN' if within else 'OUTSIDE'} ±{MARGIN}{'' if gate[f'{name}:{k}']['required'] else ' (descriptive)'}", flush=True)
    failed = [k for k, g in gate.items() if g['required'] and not g['within_margin']]
    if failed:
        print(json.dumps(gate, indent=1))
        raise SystemExit(f'Gemma reproduction gate FAILED: {failed}')
        del logits_o, logits_s
        torch.cuda.empty_cache()

    # ---- independent path: pre-hook on layer L+1 (same tensor), hand-written JumpReLU from the raw npz
    W_enc, b_enc, W_dec, b_dec, thr = (torch.as_tensor(params[k], dtype=torch.float32, device=dev)
                                       for k in ('W_enc', 'b_enc', 'W_dec', 'b_dec', 'threshold'))

    def jumprelu(x):
        pre = x @ W_enc + b_enc
        return (pre * (pre > thr)) @ W_dec + b_dec          # pre > threshold > 0 implies pre > 0 (thresholds checked below)
    if not bool((thr > 0).all()):
        raise SystemExit('Gemma Scope thresholds are not all positive; the independent JumpReLU needs an explicit ReLU')

    def independent_logits(ids):
        def pre_hook(_m, args, kwargs):
            h = args[0] if args else kwargs['hidden_states']
            new = h.clone()
            new[:, 1:] = jumprelu(h[:, 1:].float()).to(h.dtype)
            if args:
                return (new,) + tuple(args[1:]), kwargs
            kwargs['hidden_states'] = new
            return args, kwargs
        handle = model.model.layers[L + 1].register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            return run(ids).logits[0, -1].float().log_softmax(-1)
        finally:
            handle.remove()

    decode = lambda i: tok.decode([i])  # noqa: E731
    examples, worst = [], 0.0
    for text in PROMPTS:
        ids = torch.tensor([[tok.bos_token_id] + tok.encode(text, add_special_tokens=False)], device=dev)
        smask = ps.splice_mask(torch.ones_like(ids))
        hook.set(None)
        lo_full = run(ids).logits
        hook.set(lambda h: h, smask)
        li_full = run(ids).logits
        hook.set(lambda h: sae(h.float())[0], smask)
        ls_full = run(ids).logits
        hook.set(None)
        if not torch.equal(lo_full, li_full):
            raise SystemExit(f'Gemma identity splice changed the logits for {text!r}')
        lo, ls = lo_full[0, -1].float().log_softmax(-1), ls_full[0, -1].float().log_softmax(-1)
        orig, sae_top = top_tokens(lo.exp(), decode), top_tokens(ls.exp(), decode)
        po_ind = run(ids).logits[0, -1].float().softmax(-1)
        orig_ind = top_tokens(po_ind, decode)
        ls_ind = independent_logits(ids)
        worst = max(worst, compare(f'Gemma {text!r} original', orig, orig_ind, 1e-3),
                    compare(f'Gemma {text!r} with SAE', sae_top, top_tokens(ls_ind.exp(), decode), 1e-3))
        kl = float((lo.exp() * (lo - ls)).sum())
        po, psae = lo.exp(), ls.exp()
        ids_u = {t['token_id'] for t in orig + sae_top}
        examples.append(example(text, orig, sae_top, kl, {i: float(po[i]) for i in ids_u}, {i: float(psae[i]) for i in ids_u}))
        worst = max(worst, check_union(f'Gemma {text!r}', examples[-1], po_ind, ls_ind.exp(), 1e-3))
        examples[-1]['_ids'] = {id(examples[-1]['without_sae']): [t['token_id'] for t in orig],
                                id(examples[-1]['with_sae']): [t['token_id'] for t in sae_top]}
        print(f"  gemma {'same   ' if examples[-1]['same_top_token'] else 'CHANGED'} {text!r}: {orig[0]['token']!r} -> {sae_top[0]['token']!r}", flush=True)

    # ---- fp32 check of what is displayed: the same model and SAE in float32 (TF32 off) must give the same top token
    # without and with the SAE for every prompt, so every "same / changed" label is robust to bf16 rounding.
    hook.remove()
    del model
    gc.collect(); torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = False, False
    model = AutoModelForCausalLM.from_pretrained(cfg['model']['hf_id'], revision=cfg['model']['revision'],
                                                 dtype=torch.float32, attn_implementation='eager', device_map=dev).eval()
    hook = ps.LayerSplice(model.model.layers[L])
    fp32_dp = 0.0
    for e in examples:
        ids = torch.tensor([[tok.bos_token_id] + tok.encode(e['prompt'], add_special_tokens=False)], device=dev)
        smask = ps.splice_mask(torch.ones_like(ids))
        hook.set(None)
        po = run(ids).logits[0, -1].float().softmax(-1)
        hook.set(lambda h: sae(h.float())[0], smask)
        psae = run(ids).logits[0, -1].float().softmax(-1)
        hook.set(None)
        for shown, p32 in ((e['without_sae'], po), (e['with_sae'], psae)):
            if decode(int(p32.argmax())) != shown[0]['token']:
                raise SystemExit(f'Gemma fp32 check FAILED for {e["prompt"]!r}: fp32 top token {decode(int(p32.argmax()))!r} != shown {shown[0]["token"]!r}')
            fp32_dp = max(fp32_dp, max(abs(float(p32[i]) - t['p']) for i, t in zip(e['_ids'][id(shown)], shown)))
    print(f'  gemma fp32 check: top token identical for all {len(examples)} prompts, without and with SAE; '
          f'max |p_bf16 - p_fp32| over shown tokens {fp32_dp:.4f}', flush=True)
    for e in examples:
        e.pop('_ids')

    summ = [r for r in csv.DictReader(open(exp / 'summary_by_layer.csv')) if r['layer'] == str(L)][0]
    write(out, {
        'model': 'Gemma-2-2B', 'hook': f'model.layers[{L}] output (resid_post, blocks.{L}.hook_resid_post)',
        'model_revision': cfg['model']['revision'], 'dtype': 'bfloat16',
        'sae': {'id': sae_name, 'family': 'Gemma Scope (public, JumpReLU)', 'layer': L, 'architecture': 'jumprelu',
                'width': int(cfg['sae']['d_sae']), 'release_average_l0': 82, 'hf_repo': cfg['sae']['hf_repo'],
                'hf_revision': cfg['sae']['hf_revision'], 'params_npz_sha256': npz_sha},
        'replacement': 'every token position except BOS',
        'reference': {'top1_agreement': float(summ['top1_agreement_sae']), 'n_predictions': int(summ['n_predictions']),
                      'data': 'Pile validation, 512 documents (M6)', 'ev': 'validation',
                      'src': str((exp / 'summary_by_layer.csv').relative_to(REPO)), 'src_sha256': sha256(exp / 'summary_by_layer.csv')},
        'check': {'research_path': 'M6 code (pile_splicing.JumpReLUSAE + LayerSplice, pinned revisions, strict determinism)',
                  'reproduction_gate': {'n_documents': len(repro), 'summary': gate, 'documents': repro,
                                        'criterion': 'R3 Q0/Q0b procedure: mean paired per-prediction difference over the first 64 evaluation documents, 95% bootstrap CI (1000 resamples, seed 0) inside +-0.005 for dCE, KL and top-1, against both references',
                                        'references': {'m6_t4_bf16': str((exp / 'per_doc_metrics.csv').relative_to(REPO)), 'r3_fp32': str(fp32_csv.relative_to(REPO))},
                                        'hardware_note': 'M6 ran on a Tesla T4 (emulated bf16, torch 2.7.0); this build on an A10G (native bf16, torch 2.14.1)'},
                  'independent_path': 'pre-hook on layer 13 input + hand-written JumpReLU from params.npz',
                  'max_abs_prob_diff': worst, 'tolerance_prob': 1e-3,
                  'identity_control': 'logits bit-identical for every prompt', 'hook_equivalence': 'hook output == hidden_states[13]',
                  'fp32_check': {'what': 'same model and SAE in float32, TF32 off: top token without and with SAE identical to the shown bf16 result for every prompt',
                                 'max_abs_prob_diff_bf16_vs_fp32': fp32_dp}},
        'examples': examples})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['gpt2', 'gemma', 'all'], default='all')
    a = ap.parse_args()
    jobs = {'gpt2': (DATA / 'demo_gpt2.json', build_gpt2), 'gemma': (DATA / 'demo_gemma.json', build_gemma)}
    for name in (['gpt2', 'gemma'] if a.model == 'all' else [a.model]):
        out, fn = jobs[name]
        if out.exists():
            raise SystemExit(f'{out} exists; refusing to overwrite (move it aside to rebuild)')
        fn(out)


if __name__ == '__main__':
    main()
