"""Splice service: live GPT-2 Small inference with an SAE reconstruction spliced into the residual stream.

Reuses the research implementation unchanged:
* ``Splicer``, ``sae_fn``, ``noise_like_error`` and ``pad`` from scripts/shared/spliced_reconstruction_evaluation.py
  (the Phase-0 behavioural protocol). The hook is ``blocks.{L}.hook_resid_pre``, and BOS is never replaced.
* ``load_sae`` and ``reconstruction_metrics`` from src/evaluation/faithfulness_metrics.py.
* HookedTransformer ``gpt2-small`` with TransformerLens default processing, the same model object as Phase 0.

Per request (see the plan, §8.3):
1. Original pass.
2. SAE-spliced pass.
3. Identity pass, which must reproduce the original exactly.
4. ``n_random`` norm-matched random-error passes, batched.
All runs use the same tokens. Metrics use the formulas of ``owt_eval`` for one document:
* predictions at positions 1 <= t <= T-2 (teacher-forced);
* KL(p_original || p_spliced) over the full 50,257-token vocabulary;
* top-1 agreement.
The final-position next-token distribution is reported separately, because it has no target.
"""
from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import torch

from splice_lab.backend import catalog as cat
from splice_lab.backend.config import (ARCH_ORDER, BOS_ID, MAX_TOKENS, MIN_TOKENS, MODEL_NAME, NOISE_SEED, REPO,
                                       VERIFICATION_REPORT, artifact_root)

sys.path.insert(0, str(REPO))
from src.evaluation import faithfulness_metrics as fm  # noqa: E402

RESEARCH_SPLICE = REPO / 'scripts/shared/spliced_reconstruction_evaluation.py'

# Files whose content defines the served computation. A change to any of them invalidates the verification report.
CODE_FILES = (
    'splice_lab/backend/config.py', 'splice_lab/backend/catalog.py', 'splice_lab/backend/service.py',
    'splice_lab/data/catalog.json', 'scripts/shared/spliced_reconstruction_evaluation.py',
    'src/evaluation/faithfulness_metrics.py', 'src/sae/modern_sae.py', 'scripts/openwebtext/03_training_sae.py',
)


class RequestError(ValueError):
    """Invalid user input (HTTP 400)."""


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def code_hash():
    h = hashlib.sha256()
    for rel in CODE_FILES:
        h.update(rel.encode())
        h.update(sha256_file(REPO / rel).encode())
    return h.hexdigest()


def research_splice_module():
    spec = importlib.util.spec_from_file_location('research_splice', RESEARCH_SPLICE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git_revision():
    try:
        rev = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True, check=True)
        return rev.stdout.strip()
    except Exception:          # noqa: BLE001
        return 'unknown'


def gpt2_snapshot():
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache('gpt2', 'config.json')
        return Path(p).parent.name if isinstance(p, str) else 'unknown'
    except Exception:          # noqa: BLE001
        return 'unknown'


def prompt_metrics(lp_o, lp_x, toks, lens):
    """``owt_eval`` formulas for each row of ``lp_x`` against the single original row ``lp_o``.

    lp_o: [1, T, V] float32 log-probs; lp_x: [B, T, V]; toks: [1, T] token ids; lens: [1].
    Predictions at positions 1 <= t <= len-2 (target t+1 exists; BOS prediction excluded).
    Returns one dict per row of lp_x, plus the per-position KL [B, T-1] for positions 1..T-1.
    """
    dev = lp_x.device
    T = toks.shape[1]
    ar = torch.arange(T, device=dev)[None]
    m = ((ar >= 1) & (ar <= lens.to(dev)[:, None] - 2))[:, :-1]          # [1, T-1]
    tgt = toks[:, 1:].to(dev)[..., None]                                   # [1, T-1, 1]
    lo, lx = lp_o[:, :-1], lp_x[:, :-1]
    ce_o = -lo.gather(-1, tgt)[..., 0]                                     # [1, T-1]
    ce_x = -lx.gather(-1, tgt.expand(lx.shape[0], -1, -1))[..., 0]         # [B, T-1]
    kl_all = (lp_o.exp() * (lp_o - lp_x)).sum(-1)                          # [B, T]
    agree_all = lp_o.argmax(-1) == lp_x.argmax(-1)                         # [B, T]
    n = int(m.sum())
    rows = []
    for b in range(lx.shape[0]):
        rows.append({
            'n_predictions': n,
            'ce_original': float(ce_o[m].sum() / n),
            'ce_spliced': float(ce_x[b][m[0]].sum() / n),
            'delta_ce': float((ce_x[b][m[0]].sum() - ce_o[m].sum()) / n),
            'kl_mean': float(kl_all[b, :-1][m[0]].sum() / n),
            'top1_agreement': float(agree_all[b, :-1][m[0]].float().mean()),
        })
    return rows, kl_all[:, 1:], agree_all[:, 1:]


class SpliceService:
    def __init__(self, device='cuda', max_cached=24):
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available')
        from transformer_lens import HookedTransformer
        self.device = device
        self.rs = research_splice_module()
        t0 = time.time()
        self.model = HookedTransformer.from_pretrained(MODEL_NAME, device=device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.sp = self.rs.Splicer(self.model, device)
        self.load_seconds = round(time.time() - t0, 2)
        doc = cat.load()
        self.catalog_doc = doc
        self.catalog = {e['sae_id']: e for e in doc['entries']}
        self.root = artifact_root()
        self.max_cached = max_cached
        self._cache: OrderedDict = OrderedDict()
        self.lock = threading.Lock()
        self.code_hash = code_hash()
        self.provenance = {
            'model': MODEL_NAME, 'model_snapshot': gpt2_snapshot(), 'hook': 'blocks.{L}.hook_resid_pre',
            'backend_git_revision': git_revision(), 'code_hash': self.code_hash,
            'torch': torch.__version__, 'device': torch.cuda.get_device_name(0) if device == 'cuda' else device,
            'tf32_matmul': bool(torch.backends.cuda.matmul.allow_tf32),
            'research_splice_script_sha256': sha256_file(RESEARCH_SPLICE),
        }

    # ---------------------------------------------------------------- checkpoints
    def entry(self, sae_id):
        if sae_id not in self.catalog:
            raise RequestError(f'unknown sae_id {sae_id!r}')
        return self.catalog[sae_id]

    def sae(self, sae_id):
        e = self.entry(sae_id)
        if sae_id in self._cache:
            self._cache.move_to_end(sae_id)
            return self._cache[sae_id]
        path = self.root / e['path']
        digest = sha256_file(path)
        if digest != e['sha256']:
            raise RuntimeError(f'checkpoint hash mismatch for {sae_id}: {digest} != registry {e["sha256"]}')
        sae, _ = fm.load_sae(path, self.device)
        for p in sae.parameters():
            p.requires_grad_(False)
        self._cache[sae_id] = sae
        while len(self._cache) > self.max_cached:
            self._cache.popitem(last=False)
        return sae

    # ---------------------------------------------------------------- tokens
    def tokenize(self, text):
        if not isinstance(text, str) or not text.strip():
            raise RequestError('prompt is empty')
        ids = self.model.to_tokens(text, prepend_bos=True, truncate=False, move_to_device=False)[0]
        if len(ids) > MAX_TOKENS:
            raise RequestError(f'prompt has {len(ids) - 1} tokens; the GPT-2 SAEs were trained on 128-token contexts, '
                               f'so at most {MAX_TOKENS - 1} tokens are allowed')
        if len(ids) < MIN_TOKENS:
            raise RequestError('prompt needs at least 2 tokens')
        return ids

    def random_seed(self, e, seed_key):
        """Deterministic per (prompt, checkpoint): Phase-0 base seed + prompt hash."""
        arch_idx = ARCH_ORDER.index(e['architecture']) if e['architecture'] in ARCH_ORDER else 3
        prompt = int(hashlib.sha256(seed_key.encode()).hexdigest()[:8], 16) % 1_000_000
        return NOISE_SEED + 1000 * e['layer'] + e['seed'] + arch_idx + prompt

    # ---------------------------------------------------------------- main computation
    def splice(self, text, sae_id, positions='all_non_bos', n_random=8, top_k=10):
        """Public entry point: tokenise ``text`` (BOS prepended, no truncation) and splice."""
        self.entry(sae_id)
        return self.splice_ids(self.tokenize(text), sae_id, positions, n_random, top_k, seed_key=text)

    @torch.inference_mode()
    def splice_ids(self, ids, sae_id, positions='all_non_bos', n_random=8, top_k=10, seed_key=None):
        """Splice for a BOS-prefixed id tensor [T] (used directly by the verification gates)."""
        if positions not in ('all_non_bos', 'final'):
            raise RequestError("positions must be 'all_non_bos' or 'final'")
        if not 1 <= int(n_random) <= 16:
            raise RequestError('n_random must be between 1 and 16')
        if not 1 <= int(top_k) <= 20:
            raise RequestError('top_k must be between 1 and 20')
        ids = torch.as_tensor(ids, dtype=torch.long).cpu()
        if not (MIN_TOKENS <= len(ids) <= MAX_TOKENS) or int(ids[0]) != BOS_ID:
            raise RequestError('token ids must start with BOS and have 3..128 tokens')
        e = self.entry(sae_id)
        L = e['layer']
        text = seed_key if seed_key is not None else ','.join(map(str, ids.tolist()))
        with self.lock:
            t0 = time.time()
            sae = self.sae(sae_id)
            rs, sp = self.rs, self.sp
            toks, lens = rs.pad([ids], BOS_ID)
            T = toks.shape[1]
            mode = 'all' if positions == 'all_non_bos' else 'final'
            lp_o = sp.logprobs(toks, lens)                                             # [1, T, V]
            x = sp.resid(toks, L)[0]                                                   # [T, d_model]
            pos = torch.arange(1, T) if mode == 'all' else torch.tensor([T - 1])
            xm = x[pos.to(x.device)]
            x_hat, z, _ = sae(xm)
            l0 = (z > 0).sum(-1)
            recon = fm.reconstruction_metrics(xm.double().cpu(), x_hat.double().cpu(), l0.cpu())
            err_norm = float((xm - x_hat).norm(dim=-1).mean())
            lp_s = sp.logprobs(toks, lens, L, rs.sae_fn(sae), mode)
            lp_i = sp.logprobs(toks, lens, L, lambda v: v.clone(), mode)
            identity_max_abs = float((lp_i - lp_o).abs().max())
            if identity_max_abs > 1e-5:
                raise RuntimeError(f'identity control changed the output (max |dlogp| {identity_max_abs:.2e})')
            seed = self.random_seed(e, text)
            gen = torch.Generator(device=self.device).manual_seed(seed)
            lp_r = sp.logprobs(toks.repeat(n_random, 1), lens.repeat(n_random), L, rs.noise_like_error(sae, gen),
                               mode)                                                   # [n, T, V]
            (m_s,), kl_s, ag_s = prompt_metrics(lp_o, lp_s, toks, lens)
            (m_i,), _, _ = prompt_metrics(lp_o, lp_i, toks, lens)
            m_r, kl_r, ag_r = prompt_metrics(lp_o, lp_r, toks, lens)

            # final-position next-token distribution (no target)
            p_o, p_s, p_i = lp_o[0, -1].exp(), lp_s[0, -1].exp(), lp_i[0, -1].exp()
            p_r = lp_r[:, -1].exp()                                                    # [n, V]
            cand = torch.unique(torch.cat([p_o.topk(top_k).indices, p_s.topk(top_k).indices]))
            cand = cand[p_o[cand].argsort(descending=True)]
            tok = self.model.tokenizer
            top = [{'token_id': int(i), 'token': tok.decode([int(i)]),
                    'p_original': float(p_o[i]), 'p_sae': float(p_s[i]), 'p_identity': float(p_i[i]),
                    'p_random_mean': float(p_r[:, i].mean()), 'p_random_min': float(p_r[:, i].min()),
                    'p_random_max': float(p_r[:, i].max()),
                    'rank_original': int((p_o > p_o[i]).sum()) + 1, 'rank_sae': int((p_s > p_s[i]).sum()) + 1}
                   for i in cand.tolist()]
            argmax = {'original': int(p_o.argmax()), 'sae': int(p_s.argmax()), 'identity': int(p_i.argmax()),
                      'random': [int(v) for v in p_r.argmax(-1)]}
            final = {
                'kl_sae': float(kl_s[0, -1]), 'kl_identity': float((p_o * (lp_o[0, -1] - lp_i[0, -1])).sum()),
                'kl_random': [float(v) for v in kl_r[:, -1]],
                'top1_same_sae': argmax['sae'] == argmax['original'],
                'top1_same_random_rate': sum(a == argmax['original'] for a in argmax['random']) / n_random,
                'argmax_token': {k: (tok.decode([v]) if isinstance(v, int) else [tok.decode([a]) for a in v])
                                 for k, v in argmax.items()},
                'top': top,
            }
            tokens = [tok.decode([int(i)]) for i in ids.tolist()]
            per_position = [{'position': t + 1, 'token': tokens[t + 1], 'kl_sae': float(kl_s[0, t]),
                             'kl_random_mean': float(kl_r[:, t].mean()), 'top1_same_sae': bool(ag_s[0, t]),
                             'spliced': mode == 'all' or t + 1 == T - 1}
                            for t in range(T - 1)]

            def agg(key):
                v = [r[key] for r in m_r]
                return {'mean': sum(v) / len(v), 'min': min(v), 'max': max(v), 'values': v}

            random = {k: agg(k) for k in ('delta_ce', 'kl_mean', 'top1_agreement')}
            dce_r = random['delta_ce']['mean']
            kl_rm = random['kl_mean']['mean']
            elapsed = time.time() - t0

        warnings = []
        n_pred = m_s['n_predictions']
        if n_pred < 8:
            warnings.append(f'only {n_pred} teacher-forced predictions: whole-prompt metrics are very noisy')
        if mode == 'final':
            warnings.append('only the final position is replaced: whole-prompt metrics reflect one spliced position')
        return {
            'sae_id': sae_id, 'layer': L, 'method': e['method'], 'architecture': e['architecture'], 'seed': e['seed'],
            'positions': positions, 'n_tokens': T - 1, 'tokens': tokens[1:],
            'final': final,
            'prompt': {'sae': m_s, 'identity': m_i, 'random': random,
                       'ratio_delta_ce': (m_s['delta_ce'] / dce_r) if dce_r > 1e-3 else None,
                       'ratio_kl': (m_s['kl_mean'] / kl_rm) if kl_rm > 1e-6 else None},
            'per_position': per_position,
            'site': {**recon, 'mean_error_norm': err_norm, 'd_sae': e['d_sae'],
                     'positions_reconstructed': int(len(pos))},
            'controls': {'identity_max_abs_logprob_diff': identity_max_abs, 'n_random': n_random,
                         'random_seed': seed},
            'checkpoint': {'path': e['path'], 'sha256': e['sha256'], 'registry_family': e['registry_family'],
                           'reference': e['reference']},
            'provenance': {**self.provenance, 'elapsed_ms': round(1000 * elapsed, 1)},
            'warnings': warnings,
        }


def verification_status(service_code_hash):
    """Return (verified: bool, report_summary) for the current code."""
    import json
    if not VERIFICATION_REPORT.is_file():
        return False, {'reason': 'no verification report'}
    rep = json.loads(VERIFICATION_REPORT.read_text())
    if rep.get('code_hash') != service_code_hash:
        return False, {'reason': 'code changed since verification', 'report_code_hash': rep.get('code_hash')}
    if not rep.get('all_critical_passed'):
        return False, {'reason': 'critical verification gates failed'}
    return True, {'generated_utc': rep.get('generated_utc'), 'report_sha256': sha256_file(VERIFICATION_REPORT)}
