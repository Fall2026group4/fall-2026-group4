"""Live next-token inference for the playground: any prompt, one prediction per SAE architecture (ReLU, TopK, JumpReLU).

Fixed configurations (audit: splice_lab/PROGRESS.md, "Three-architecture playground"):
* GPT-2 Small: TransformerLens ``gpt2-small``, ``blocks.8.hook_resid_pre``; in-house SAEs ``L8/base/{relu,topk,jumprelu}/s42``
  (width 3,072, seed 42, 15k steps; OWT-validation L0 134.9 / 128 / 132.5, matched within 10 % of 128). Splicing uses the
  research ``Splicer`` and ``sae_fn``; checkpoints load through ``SpliceService.sae`` (SHA-256 checked against catalog.json).
* Gemma-2-2B: HF model at the M6-pinned revision, float32 (TF32 off; M6 used bf16, see PROGRESS.md), eager attention,
  ``use_cache=False``, strict determinism; layer-12 ``resid_post``; Gemma Scope ``layer_12/width_16k/average_l0_82``
  (JumpReLU; params.npz SHA-256 = M6 gates.json V5) via ``pile_splicing.JumpReLUSAE`` and ``LayerSplice``.
  No ReLU or TopK SAE exists for Gemma-2-2B in this project: those are reported as unavailable, never computed.
In every case the reconstruction replaces every non-BOS position (research protocol); BOS is never replaced.

Per request: one tokenisation shared by all passes; one original pass; one identity pass that must reproduce the original
final-position output (GPT-2 <= 1e-5, Gemma bit-identical); one spliced pass per SAE. Metrics per SAE:
* at the final position (the prediction shown): KL(p_original || p_SAE) over the full vocabulary (float64 from the float32
  log-softmax), top token preserved, confidence change = p_SAE(t) - p_original(t) for t = the original top token;
* over all replaced tokens of the prompt (``faithfulness_metrics.reconstruction_metrics``): mean cosine, normalized error
  (``relative_sq_error`` = ||x - x_hat||^2 / ||x||^2) and L0 (mean active features per token).
Inputs longer than the research context (GPT-2 127, Gemma 1023 prompt tokens) are refused, never truncated.
"""
from __future__ import annotations

import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')      # strict determinism (as M6); before CUDA init

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from splice_lab.backend.config import REPO  # noqa: E402

TOP = 5
MAX_CHARS = 4000
ARCHS = ('relu', 'topk', 'jumprelu')
GPT2_SAES = {a: f'L8/base/{a}/s42' for a in ARCHS}
GEMMA_LAYER = 12
M6 = REPO / 'results/gemma2_pile/gemma_scope_splicing'
GPT2_REF = REPO / 'results/openwebtext/spliced_evaluation/per_run.csv'
LIVE_REPORT = REPO / 'splice_lab/data/live_verification.json'
LIVE_CODE = [Path(__file__), REPO / 'splice_lab/backend/service.py', REPO / 'splice_lab/backend/config.py',
             REPO / 'splice_lab/backend/catalog.py', REPO / 'splice_lab/data/catalog.json',
             REPO / 'scripts/shared/spliced_reconstruction_evaluation.py', REPO / 'scripts/openwebtext/03_training_sae.py',
             REPO / 'src/evaluation/pile_splicing.py', REPO / 'src/evaluation/faithfulness_metrics.py',
             M6 / 'preregistration.json', M6 / 'gates.json']


class InputError(ValueError):
    """The prompt cannot be processed (empty, too long); shown to the user as is."""


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def live_code_hash() -> str:
    h = hashlib.sha256()
    for p in LIVE_CODE:
        h.update(p.relative_to(REPO).as_posix().encode() + b'\0' + bytes.fromhex(sha256(p)))
    return h.hexdigest()


def enable_determinism():
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False     # plain fp32 arithmetic
    torch.use_deterministic_algorithms(True)


def clean(text) -> str:
    if not isinstance(text, str):
        raise InputError('prompt must be text')
    if len(text) > MAX_CHARS:
        raise InputError(f'prompt is longer than {MAX_CHARS:,} characters')
    text = text.rstrip()
    if not text.strip():
        raise InputError('prompt is empty')
    return text


def top_list(p, decode):
    return [{'token': decode(i), 'token_id': i, 'p': float(p[i])} for i in p.topk(TOP).indices.tolist()]


def sae_result(arch, lp_o, lp_s, x_all, x_hat_all, l0, decode):
    """One SAE: final-position prediction and behaviour metrics, reconstruction metrics over all replaced tokens."""
    from src.evaluation import faithfulness_metrics as fm
    lo, ls = lp_o.double(), lp_s.double()
    po, ps_ = lo.exp(), ls.exp()
    i_o = int(po.argmax())
    rec = fm.reconstruction_metrics(x_all.double().cpu(), x_hat_all.double().cpu(), l0.cpu())
    return {
        'arch': arch, 'available': True,
        'top': top_list(ps_, decode),
        'metrics': {
            'kl': float((po * (lo - ls)).sum()),
            'same_top_token': int(ps_.argmax()) == i_o,
            'confidence_change': float(ps_[i_o] - po[i_o]),
            'cosine': rec['cosine'],
            'normalized_error': rec['relative_sq_error'],
            'l0': rec['l0'],
        },
    }


class GPT2Live:
    key, label, max_tokens = 'gpt2', 'GPT-2 Small', 127

    def __init__(self, device='cuda'):
        from splice_lab.backend.service import SpliceService, verification_status
        self.svc = SpliceService(device=device)
        ok, info = verification_status(self.svc.code_hash)
        if not ok:
            raise RuntimeError(f'GPT-2 splicing code not verified (gates G1-G17): {info}')
        self.entries = {a: self.svc.entry(i) for a, i in GPT2_SAES.items()}
        layers = {e['layer'] for e in self.entries.values()}
        if len(layers) != 1:
            raise RuntimeError('GPT-2 SAEs are not at the same layer')
        self.layer = layers.pop()
        self.saes = {a: self.svc.sae(i) for a, i in GPT2_SAES.items()}   # SHA-256 checked against catalog.json
        self.model, self.sp, self.rs = self.svc.model, self.svc.sp, self.svc.rs
        self.decode = lambda i: self.model.tokenizer.decode([int(i)])  # noqa: E731
        rows = {r['checkpoint_sha256']: r for r in csv.DictReader(open(GPT2_REF)) if r['intervention'] == 'sae_reconstruction'}
        self.info = {a: {'available': True, 'sae_id': GPT2_SAES[a], 'checkpoint': e['path'], 'sha256': e['sha256'],
                         'width': e['d_sae'], 'layer': self.layer,
                         'heldout': {'top1_agreement': float(rows[e['sha256']]['owt__top1_agreement']),
                                     'n_predictions': int(rows[e['sha256']]['owt__n_predictions']),
                                     'l0': float(rows[e['sha256']]['owt_val_recon__l0']),
                                     'data': 'OpenWebText validation', 'ev': 'validation'}}
                     for a, e in self.entries.items()}

    def tokenize(self, text):
        ids = self.model.to_tokens(clean(text), prepend_bos=True, truncate=False, move_to_device=False)[0].tolist()
        if len(ids) - 1 > self.max_tokens:
            raise InputError(f'prompt has {len(ids) - 1} tokens; GPT-2 accepts at most {self.max_tokens} '
                             '(the context length the SAEs were trained on)')
        return ids

    @torch.inference_mode()
    def predict(self, text):
        ids = self.tokenize(text)
        toks, lens = self.rs.pad([ids], ids[0])
        sp, L = self.sp, self.layer
        lp_o = sp.logprobs(toks, lens)[0, -1]
        lp_i = sp.logprobs(toks, lens, L, lambda v: v.clone(), 'all')[0, -1]
        d_id = float((lp_i - lp_o).abs().max())
        if d_id > 1e-5:
            raise RuntimeError(f'identity control changed the output (max |dlogp| {d_id:.2e})')
        x_all = sp.resid(toks, L)[0, 1:]                        # every replaced (non-BOS) position
        out = []
        for a in ARCHS:
            sae = self.saes[a]
            lp_s = sp.logprobs(toks, lens, L, self.rs.sae_fn(sae), 'all')[0, -1]
            x_hat_all, z, _ = sae(x_all)
            out.append(sae_result(a, lp_o, lp_s, x_all, x_hat_all, (z > 0).sum(-1), self.decode))
        return ids, lp_o, out


class GemmaLive:
    key, label, max_tokens = 'gemma', 'Gemma-2-2B', 1023

    def __init__(self, device='cuda'):
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from src.evaluation import pile_splicing as ps
        self.ps = ps
        cfg = json.loads((M6 / 'preregistration.json').read_text())
        gates = json.loads((M6 / 'gates.json').read_text())
        name = cfg['sae']['ids'][str(GEMMA_LAYER)]
        enable_determinism()
        self.tok = AutoTokenizer.from_pretrained(cfg['tokenization']['tokenizer'], revision=cfg['tokenization']['revision'])
        self.model = AutoModelForCausalLM.from_pretrained(cfg['model']['hf_id'], revision=cfg['model']['revision'],
                                                          dtype=torch.float32, attn_implementation='eager',
                                                          device_map=device).eval()
        ps.check_pinned_commit(getattr(self.model.config, '_commit_hash', None), cfg['model']['revision'], 'model')
        npz = Path(hf_hub_download(repo_id=cfg['sae']['hf_repo'], filename=f'{name}/params.npz',
                                   revision=cfg['sae']['hf_revision']))
        digest = sha256(npz)
        if digest != gates['V5']['params_npz_sha256'][name]:
            raise RuntimeError('Gemma Scope params.npz SHA-256 differs from M6 gate V5')
        with np.load(npz) as z:
            params = {k: z[k] for k in z.files}
        self.sae = ps.JumpReLUSAE(params, int(cfg['sae']['d_in']), int(cfg['sae']['d_sae']), device=device)
        self.hook = ps.LayerSplice(self.model.model.layers[GEMMA_LAYER])
        self.device = device
        self.decode = lambda i: self.tok.decode([int(i)])  # noqa: E731
        summ = [r for r in csv.DictReader(open(M6 / 'summary_by_layer.csv')) if r['layer'] == str(GEMMA_LAYER)][0]
        none = {'available': False, 'reason': 'No ReLU or TopK SAE exists for Gemma-2-2B in this project'}
        self.info = {
            'relu': none, 'topk': none,
            'jumprelu': {'available': True, 'sae_id': name, 'hf_repo': cfg['sae']['hf_repo'], 'hf_revision': cfg['sae']['hf_revision'],
                         'params_npz_sha256': digest, 'width': int(cfg['sae']['d_sae']), 'layer': GEMMA_LAYER,
                         'model_revision': cfg['model']['revision'], 'dtype': 'float32',
                         'heldout': {'top1_agreement': float(summ['top1_agreement_sae']), 'n_predictions': int(summ['n_predictions']),
                                     'l0': float(summ['l0']), 'data': 'Pile validation (M6, bf16)', 'ev': 'validation'}},
        }

    def tokenize(self, text):
        ids = [self.tok.bos_token_id] + self.tok.encode(clean(text), add_special_tokens=False)
        if len(ids) - 1 > self.max_tokens:
            raise InputError(f'prompt has {len(ids) - 1} tokens; Gemma accepts at most {self.max_tokens} '
                             '(the research context length)')
        return ids

    def _run(self, ids):
        with torch.inference_mode():
            return self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits

    def predict(self, text):
        ids_l = self.tokenize(text)
        ids = torch.tensor([ids_l], device=self.device)
        mask = self.ps.splice_mask(torch.ones_like(ids))
        h = self.hook
        try:
            h.set(None)
            lo = self._run(ids)[0, -1]
            x_all = h.captured[0, 1:]
            h.set(lambda v: v, mask)
            li = self._run(ids)[0, -1]
            h.set(lambda v: self.sae(v.float())[0], mask)
            ls = self._run(ids)[0, -1]
        finally:
            h.set(None)
        if not torch.equal(li, lo):
            raise RuntimeError('identity splice changed the output')
        with torch.inference_mode():
            x_hat_all, l0 = self.sae(x_all.float())
        lp_o = lo.float().log_softmax(-1)
        return ids_l, lp_o, [sae_result('jumprelu', lp_o, ls.float().log_softmax(-1), x_all.float(), x_hat_all, l0, self.decode)]


class Live:
    """Both models, loaded once (GPT-2 first) and kept resident; one lock serialises GPU work."""

    def __init__(self, device='cuda'):
        self.device = device
        self.models = {}
        self.status = {'gpt2': 'loading', 'gemma': 'loading'}
        self.errors = {}
        self.lock = threading.Lock()

    def load(self, which=('gpt2', 'gemma')):
        enable_determinism()
        for key in which:
            try:
                t0 = time.perf_counter()
                self.models[key] = (GPT2Live if key == 'gpt2' else GemmaLive)(self.device)
                self.status[key] = 'ready'
                self.models[key].load_seconds = round(time.perf_counter() - t0, 1)
            except Exception as exc:                               # noqa: BLE001
                self.status[key], self.errors[key] = 'error', f'{type(exc).__name__}: {exc}'

    def predict(self, key, text):
        """Response: original top token (for the comparison), and one entry per architecture in ARCHS order;
        architectures without a checkpoint for this model are {'arch', 'available': False, 'reason'}."""
        if self.status.get(key) != 'ready':
            raise RuntimeError(f'{key} is {self.status.get(key, "unknown")}')
        m = self.models[key]
        t0 = time.perf_counter()
        with self.lock:
            ids, lp_o, rows = m.predict(text)
        by_arch = {r['arch']: r for r in rows}
        po = lp_o.double().exp()
        i_o = int(po.argmax())
        return {
            'model': key,
            'n_tokens': len(ids) - 1,
            'tokens': [m.decode(i) for i in ids[1:]],
            'original_top': {'token': m.decode(i_o), 'token_id': i_o, 'p': float(po[i_o])},
            'saes': [by_arch.get(a) or {'arch': a, 'available': False, 'reason': m.info[a]['reason']} for a in ARCHS],
            'elapsed_ms': round(1000 * (time.perf_counter() - t0), 1),
        }
