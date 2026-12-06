"""Live next-token inference for the playground: any prompt, without vs with the SAE, GPT-2 Small and Gemma-2-2B.

Fixed configurations (the same as data/demo_*.json and splice_lab/README.md):
* GPT-2 Small: TransformerLens ``gpt2-small``, ``blocks.8.hook_resid_pre``, in-house TopK SAE ``L8/base/topk/s42``.
  The research ``Splicer`` and ``sae_fn`` (scripts/shared/spliced_reconstruction_evaluation.py) do the splicing, and
  the checkpoint is loaded through ``SpliceService.sae`` (SHA-256 checked against catalog.json).
* Gemma-2-2B: HF model at the M6-pinned revision, float32 (TF32 off; M6 used bf16, see PROGRESS.md), eager attention, ``use_cache=False``, strict determinism;
  layer-12 ``resid_post`` (output of ``model.layers[12]``); Gemma Scope ``layer_12/width_16k/average_l0_82`` loaded with
  ``pile_splicing.JumpReLUSAE`` (params.npz SHA-256 must equal M6 gates.json V5), spliced with ``LayerSplice``.
In both models the reconstruction replaces every non-BOS position (research protocol); BOS is never replaced.

Per request: one tokenisation shared by the original, SAE and identity passes. The identity pass must reproduce the
original final-position output (GPT-2 <= 1e-5, Gemma bit-identical), otherwise the request fails. All metrics refer to
the final position, i.e. the distribution that is displayed:
* KL(p_without || p_with) over the full vocabulary, float64 from the float32 log-softmax;
* confidence change = p_with(t) - p_without(t) for t = the original top token;
* reconstruction cosine(x, x_hat) and relative error ||x - x_hat||^2 / ||x||^2 of the activation at the last token.
Inputs longer than the research context (GPT-2 127, Gemma 1023 prompt tokens) are refused, never truncated.
"""
from __future__ import annotations

import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')      # strict determinism (as M6); before CUDA init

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
GPT2_SAE = 'L8/base/topk/s42'
GEMMA_LAYER = 12
M6 = REPO / 'results/gemma2_pile/gemma_scope_splicing'
LIVE_REPORT = REPO / 'splice_lab/data/live_verification.json'
LIVE_CODE = [Path(__file__), REPO / 'splice_lab/backend/service.py', REPO / 'splice_lab/backend/config.py',
             REPO / 'splice_lab/backend/catalog.py', REPO / 'splice_lab/data/catalog.json',
             REPO / 'scripts/shared/spliced_reconstruction_evaluation.py', REPO / 'src/evaluation/pile_splicing.py',
             REPO / 'src/evaluation/faithfulness_metrics.py', M6 / 'preregistration.json', M6 / 'gates.json']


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


def result(model, ids, decode, lp_o, lp_s, x, x_hat, x_all, x_hat_all, t0):
    """Common response from final-position log-probs (float32 [V]) and activations at the last token / all replaced."""
    lo, ls = lp_o.double(), lp_s.double()
    po, ps_ = lo.exp(), ls.exp()
    kl = float((po * (lo - ls)).sum())
    i_o, i_s = int(po.argmax()), int(ps_.argmax())
    top_o, top_s = po.topk(TOP).indices.tolist(), ps_.topk(TOP).indices.tolist()
    union = list(dict.fromkeys(top_o + top_s))
    union.sort(key=lambda i: -float(po[i]))
    x, x_hat = x.double(), x_hat.double()
    xa, xha = x_all.double(), x_hat_all.double()
    cos_all = torch.nn.functional.cosine_similarity(xa, xha, dim=-1)
    rel_all = ((xa - xha).pow(2).sum(-1) / xa.pow(2).sum(-1))
    return {
        'model': model,
        'n_tokens': len(ids) - 1,
        'tokens': [decode(i) for i in ids[1:]],
        'without_sae': [{'token': decode(i), 'token_id': i, 'p': float(po[i])} for i in top_o],
        'with_sae': [{'token': decode(i), 'token_id': i, 'p': float(ps_[i])} for i in top_s],
        'union': [{'token': decode(i), 'token_id': i, 'p_without': float(po[i]), 'p_with': float(ps_[i])} for i in union],
        'metrics': {
            'same_top_token': i_o == i_s,
            'confidence_change': float(ps_[i_o] - po[i_o]),
            'kl': kl,
            'cosine': float(torch.nn.functional.cosine_similarity(x, x_hat, dim=0)),
            'relative_error': float((x - x_hat).pow(2).sum() / x.pow(2).sum()),
        },
        'all_positions': {'n_replaced': int(xa.shape[0]), 'cosine_mean': float(cos_all.mean()),
                          'relative_error_mean': float(rel_all.mean())},
        'elapsed_ms': round(1000 * (time.perf_counter() - t0), 1),
    }


class GPT2Live:
    key, label, max_tokens = 'gpt2', 'GPT-2 Small', 127

    def __init__(self, device='cuda'):
        from splice_lab.backend.service import SpliceService, verification_status
        self.svc = SpliceService(device=device)
        ok, info = verification_status(self.svc.code_hash)
        if not ok:
            raise RuntimeError(f'GPT-2 splicing code not verified (gates G1-G17): {info}')
        self.entry = self.svc.entry(GPT2_SAE)
        self.layer = self.entry['layer']
        self.sae = self.svc.sae(GPT2_SAE)                       # SHA-256 checked against catalog.json
        self.model, self.sp, self.rs = self.svc.model, self.svc.sp, self.svc.rs
        self.decode = lambda i: self.model.tokenizer.decode([int(i)])  # noqa: E731
        self.identity = {'sae_id': GPT2_SAE, 'checkpoint': self.entry['path'], 'sha256': self.entry['sha256'],
                         'hook': f'blocks.{self.layer}.hook_resid_pre', 'model': 'gpt2-small (TransformerLens)'}

    def tokenize(self, text):
        ids = self.model.to_tokens(clean(text), prepend_bos=True, truncate=False, move_to_device=False)[0].tolist()
        if len(ids) - 1 > self.max_tokens:
            raise InputError(f'prompt has {len(ids) - 1} tokens; GPT-2 accepts at most {self.max_tokens} '
                             '(the context length the SAE was trained on)')
        return ids

    @torch.inference_mode()
    def predict(self, text):
        t0 = time.perf_counter()
        ids = self.tokenize(text)
        toks, lens = self.rs.pad([ids], ids[0])
        sp, L = self.sp, self.layer
        lp_o = sp.logprobs(toks, lens)[0, -1]
        lp_s = sp.logprobs(toks, lens, L, self.rs.sae_fn(self.sae), 'all')[0, -1]
        lp_i = sp.logprobs(toks, lens, L, lambda v: v.clone(), 'all')[0, -1]
        d_id = float((lp_i - lp_o).abs().max())
        if d_id > 1e-5:
            raise RuntimeError(f'identity control changed the output (max |dlogp| {d_id:.2e})')
        x_all = sp.resid(toks, L)[0, 1:]                        # every replaced (non-BOS) position
        x_hat_all = self.sae(x_all)[0]
        return result(self.key, ids, self.decode, lp_o, lp_s, x_all[-1], x_hat_all[-1], x_all, x_hat_all, t0)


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
        self.identity = {'sae_id': name, 'hf_repo': cfg['sae']['hf_repo'], 'hf_revision': cfg['sae']['hf_revision'],
                         'params_npz_sha256': digest, 'model_revision': cfg['model']['revision'],
                         'hook': f'model.layers[{GEMMA_LAYER}] output (resid_post)', 'dtype': 'float32'}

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
        t0 = time.perf_counter()
        ids_l = self.tokenize(text)
        ids = torch.tensor([ids_l], device=self.device)
        mask = self.ps.splice_mask(torch.ones_like(ids))
        h = self.hook
        try:
            h.set(None)
            lo = self._run(ids)[0, -1]
            x_all = h.captured[0, 1:]
            h.set(lambda v: self.sae(v.float())[0], mask)
            ls = self._run(ids)[0, -1]
            h.set(lambda v: v, mask)
            li = self._run(ids)[0, -1]
        finally:
            h.set(None)
        if not torch.equal(li, lo):
            raise RuntimeError('identity splice changed the output')
        with torch.inference_mode():
            x_hat_all = self.sae(x_all.float())[0]
        return result(self.key, ids_l, self.decode, lo.float().log_softmax(-1), ls.float().log_softmax(-1),
                      x_all[-1].float(), x_hat_all[-1], x_all.float(), x_hat_all, t0)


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
        if self.status.get(key) != 'ready':
            raise RuntimeError(f'{key} is {self.status.get(key, "unknown")}')
        with self.lock:
            return self.models[key].predict(text)
