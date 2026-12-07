"""Paragraph generation for the playground: greedy continuation by the original model and by each SAE-spliced model.

Plan and gates G1-G8: splice_lab/PROGRESS.md, "Paragraph generation".

* Reuses the loaded ``live.GPT2Live`` / ``live.GemmaLive`` objects: same tokenisation, SHA-checked checkpoints, sites
  (GPT-2 ``blocks.8.hook_resid_pre``; Gemma layer-12 ``resid_post``), SAE functions and float32 / determinism settings.
* Streams: ``original`` plus one per available SAE. Every stream gets the same prompt tokens and the same ``Decoding``:
  greedy argmax (default, deterministic) or sampling with temperature / top-k / top-p and an optional repetition
  penalty, processed in the Hugging Face order. Sampling uses common random numbers: one uniform per step from the
  seed, shared by all streams, mapped through the processed distribution's CDF in vocabulary order. A stream stops at
  EOS or at its token budget. Plan, gates R0-R5 and the decoding study: PROGRESS.md, "Decoding study".
* The SAE reconstruction replaces the activation at every non-BOS position, prompt and generated tokens alike; BOS
  never. Each stream keeps its own KV cache: prefill splices positions 1..n-1, each decode step splices the one new
  position. The SAE acts per position and the model is causal, so this equals recomputing the full spliced sequence at
  every step (checked numerically by gate G2).
* Budget: min(requested, context limit - prompt tokens), BOS excluded; limits GPT-2 127, Gemma 1023 (prompt + generated).
* Metrics: *free-running* (each stream continues its own text; descriptive) and *teacher-forced* on the original
  model's continuation (identical prefixes for every model; one uncached pass, as in the research pipeline). Token
  distributions conditioned on different generated prefixes are never compared.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from splice_lab.backend import live as lv

LENGTHS = (64, 128, 256)
LIMIT = {'gpt2': lv.GPT2Live.max_tokens, 'gemma': lv.GemmaLive.max_tokens}
GEN_REPORT = lv.REPO / 'splice_lab/data/generation_verification.json'
DEC_REPORT = lv.REPO / 'splice_lab/data/decoding_verification.json'
PRESETS_FILE = lv.REPO / 'splice_lab/data/decoding_presets.json'          # written by scripts/decoding_study.py
GEN_CODE = [*lv.LIVE_CODE, lv.Path(__file__)]


def gen_code_hash() -> str:
    import hashlib
    h = hashlib.sha256()
    for p in GEN_CODE:
        h.update(p.relative_to(lv.REPO).as_posix().encode() + b'\0' + bytes.fromhex(lv.sha256(p)))
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- model adapters
class GPT2Adapter:
    """TransformerLens GPT-2 with a per-stream ``TransformerLensKeyValueCache``; hook at ``blocks.L.hook_resid_pre``."""

    def __init__(self, m: lv.GPT2Live):
        self.m, self.model = m, m.model
        self.hook_name = f'blocks.{m.layer}.hook_resid_pre'
        self.eos = self.model.tokenizer.eos_token_id
        self.device = self.model.cfg.device
        self.replaced = None                                       # list of (start, n_replaced, n_new) when recording
        self.last_offset = 0.0
        self._off = None

    def _offset_weights(self):
        """TransformerLens's default processing centres the unembedding, so its logits are the Hugging Face logits minus
        their mean over the vocabulary. Softmax ignores that shift; the CTRL repetition penalty does not (it divides
        positive and multiplies negative logits). The mean is n . (gamma * e_mean) + beta . e_mean, with n the final
        normalised residual and gamma, beta, e_mean from the original HF weights (ln_f and the mean token embedding)."""
        if self._off is None:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            w = load_file(hf_hub_download('gpt2', 'model.safetensors'))
            k = lambda n: w[n] if n in w else w['transformer.' + n]  # noqa: E731
            e_mean = k('wte.weight').double().mean(0)
            self._off = ((k('ln_f.weight').double() * e_mean).float().to(self.device), float(k('ln_f.bias').double() @ e_mean))
        return self._off

    def decode(self, ids):
        return self.model.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def sae_fns(self):
        return {a: self.m.rs.sae_fn(self.m.saes[a]) for a in lv.ARCHS}

    def new_cache(self):
        from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache
        return TransformerLensKeyValueCache.init_cache(self.model.cfg, self.device, 1)

    @torch.inference_mode()
    def forward(self, new_ids, cache, fn, prefill):
        """Logits (float32) at the last new position; the splice covers every new non-BOS position."""
        start = 1 if prefill else 0
        hooks = []
        if fn is not None:
            def hook(resid, hook):
                resid[0, start:] = fn(resid[0, start:].float()).to(resid.dtype)
                if self.replaced is not None:
                    self.replaced.append((start, resid.shape[1] - start, resid.shape[1]))
                return resid
            hooks = [(self.hook_name, hook)]
        w_off, b_off = self._offset_weights()
        def offset(n, hook):                                       # read-only: records the logit offset (see above)
            self.last_offset = float(n[0, -1].float() @ w_off) + b_off
        hooks.append(('ln_final.hook_normalized', offset))
        toks = torch.tensor([new_ids], device=self.device)
        with self.model.hooks(fwd_hooks=hooks):
            logits = self.model(toks, past_kv_cache=cache)
        return logits[0, -1].float()

    @torch.inference_mode()
    def teacher_forced(self, ids, fn, first):
        """Uncached research path (``Splicer.logprobs``) over the full sequence: log-probs at positions first..T-2."""
        toks, lens = self.m.rs.pad([ids], ids[0])
        if fn is None:
            lp = self.m.sp.logprobs(toks, lens)
        else:
            lp = self.m.sp.logprobs(toks, lens, self.m.layer, fn, 'all')
        return lp[0, first:-1]

    @torch.inference_mode()
    def activations(self, ids):
        toks, _ = self.m.rs.pad([ids], ids[0])
        return self.m.sp.resid(toks, self.m.layer)[0, 1:]

    def reconstruct(self, arch, x):
        x_hat, z, _ = self.m.saes[arch](x)
        return x_hat, (z > 0).sum(-1)


class GemmaAdapter:
    """HF Gemma-2-2B (float32, eager attention) with its own cache per stream; ``LayerSplice`` on layer 12."""

    def __init__(self, m: lv.GemmaLive):
        self.m, self.model, self.hook = m, m.model, m.hook
        self.eos = m.tok.eos_token_id
        self.device = m.device
        self.replaced = None

    def decode(self, ids):
        return self.m.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def sae_fns(self):
        return {'jumprelu': lambda v: self.m.sae(v.float())[0]}

    def new_cache(self):
        return {'pkv': None, 'len': 0}

    def forward(self, new_ids, cache, fn, prefill):
        ids = torch.tensor([new_ids], device=self.device)
        n = ids.shape[1]
        mask = torch.ones_like(ids, dtype=torch.bool)
        if prefill:
            mask[:, 0] = False                                     # = pile_splicing.splice_mask for one sequence
        if self.replaced is not None and fn is not None:
            self.replaced.append((1 if prefill else 0, int(mask.sum()), n))
        try:
            self.hook.set(fn, mask if fn is not None else None)
            with torch.inference_mode():
                out = self.model(input_ids=ids, attention_mask=torch.ones(1, cache['len'] + n, dtype=torch.long,
                                                                          device=self.device),
                                 past_key_values=cache['pkv'], use_cache=True, logits_to_keep=1)
        finally:
            self.hook.set(None)
        cache['pkv'], cache['len'] = out.past_key_values, cache['len'] + n
        return out.logits[0, -1].float()

    def teacher_forced(self, ids, fn, first):
        """Uncached, as ``GemmaLive.predict`` (use_cache=False); only the needed positions go through the LM head."""
        t = torch.tensor([ids], device=self.device)
        mask = self.m.ps.splice_mask(torch.ones_like(t))
        keep = len(ids) - first
        try:
            self.hook.set(fn, mask if fn is not None else None)
            with torch.inference_mode():
                logits = self.model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False,
                                    logits_to_keep=keep).logits
        finally:
            self.hook.set(None)
        return logits[0, :-1].float().log_softmax(-1)

    def activations(self, ids):
        t = torch.tensor([ids], device=self.device)
        try:
            self.hook.set(None)
            with torch.inference_mode():
                self.model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False, logits_to_keep=1)
        finally:
            self.hook.set(None)
        return self.hook.captured[0, 1:].float()

    def reconstruct(self, arch, x):
        with torch.inference_mode():
            return self.m.sae(x.float())


ADAPTERS = {'gpt2': GPT2Adapter, 'gemma': GemmaAdapter}


# --------------------------------------------------------------------------------------------- decoding
@dataclass(frozen=True)
class Decoding:
    """Decoding settings, identical for every stream of a request. Defaults = plain greedy (the verified path)."""
    method: str = 'greedy'                                         # 'greedy' | 'sample'
    temperature: float = 1.0
    top_k: int = 0                                                 # 0 = off
    top_p: float = 1.0                                             # 1 = off
    repetition_penalty: float = 1.0                                # 1 = off
    seed: int = 0

    def __post_init__(self):
        ok = (self.method in ('greedy', 'sample') and 0.05 <= self.temperature <= 2.0 and 0 <= self.top_k <= 1000
              and 0.05 <= self.top_p <= 1.0 and 1.0 <= self.repetition_penalty <= 2.0 and 0 <= self.seed < 2**31)
        if not ok:
            raise lv.InputError('decoding settings out of range')

    @property
    def plain_greedy(self):
        return self.method == 'greedy' and self.repetition_penalty == 1.0

    def as_dict(self):
        return {'method': self.method, 'temperature': self.temperature, 'top_k': self.top_k, 'top_p': self.top_p,
                'repetition_penalty': self.repetition_penalty, 'seed': self.seed}


GREEDY = Decoding()


def process(logits, history, dec: Decoding, offset: float = 0.0):
    """Processed scores (float32), Hugging Face order and rules: repetition penalty over ``history`` (prompt incl. BOS
    + generated ids; CTRL: negative scores x penalty, positive / penalty; applied to ``logits + offset``, the logits
    on the Hugging Face scale, see ``GPT2Adapter._offset_weights``), then for sampling temperature, top-k, top-p
    (keeping at least one token). Checked against the HF processors by gate R2."""
    scores = logits.float().clone()
    if dec.repetition_penalty != 1.0 and history:
        scores = scores + offset
        idx = torch.tensor(sorted(set(history)), device=scores.device)
        sc = scores[idx]
        scores[idx] = torch.where(sc < 0, sc * dec.repetition_penalty, sc / dec.repetition_penalty)
    if dec.method == 'greedy':
        return scores
    if dec.temperature != 1.0:
        scores = scores / dec.temperature
    if dec.top_k > 0:
        kth = torch.topk(scores, min(dec.top_k, scores.numel())).values[-1]
        scores = scores.masked_fill(scores < kth, float('-inf'))
    if dec.top_p < 1.0:
        srt, order = torch.sort(scores, descending=False)
        remove = srt.softmax(-1).cumsum(-1) <= (1 - dec.top_p)
        remove[-1:] = False
        scores = scores.masked_fill(remove.scatter(0, order, remove), float('-inf'))
    return scores


def uniforms(dec: Decoding, n):
    """Common random numbers: one uniform per step from the seed (float64, CPU, platform-independent generator)."""
    g = torch.Generator().manual_seed(dec.seed)
    return torch.rand(n, generator=g, dtype=torch.float64).tolist()


# --------------------------------------------------------------------------------------------- generation
@dataclass
class Stream:
    name: str                                                      # 'original' or an architecture
    fn: object                                                     # None for the original model
    cache: object = None
    ids: list = field(default_factory=list)                        # generated token ids
    chosen_lp: list = field(default_factory=list)                  # log p of each chosen token (verification)
    margins: list = field(default_factory=list)                    # top-1 minus top-2 log p at each step (greedy)
    logits: object = None                                          # logits for the next choice
    offset: float = 0.0                                            # logits + offset = Hugging Face-scale logits
    text: str = ''
    stop: str | None = None


@dataclass
class Plan:
    key: str
    ids: list                                                      # prompt ids, BOS first
    requested: int
    budget: int
    decoding: Decoding = GREEDY

    @property
    def n_prompt(self):
        return len(self.ids) - 1

    @property
    def context_cut(self):
        return self.budget < self.requested


def prepare(m, key, text, max_new, decoding: Decoding = GREEDY) -> Plan:
    """Tokenise and fix the budget; raises ``live.InputError`` with a message for the user."""
    if max_new not in LENGTHS:
        raise lv.InputError(f'length must be one of {", ".join(map(str, LENGTHS))}')
    ids = m.tokenize(text)
    room = LIMIT[key] - (len(ids) - 1)
    if room <= 0:
        raise lv.InputError(f'the prompt uses all {LIMIT[key]} tokens of {m.label}\'s context; shorten it to generate')
    return Plan(key, ids, max_new, min(max_new, room), decoding)


def _choose(s: Stream, plan: Plan, u: float):
    """Next token of one stream. Plain greedy is the verified argmax path; otherwise the processed scores give an
    argmax (greedy + penalty) or an inverse-CDF sample at the shared uniform ``u``."""
    lp = s.logits.log_softmax(-1)
    dec = plan.decoding
    if dec.plain_greedy:
        top2 = lp.topk(2)
        tok = int(top2.indices[0])
        s.margins.append(float(top2.values[0] - top2.values[1]))
    else:
        scores = process(s.logits, plan.ids + s.ids, dec, s.offset)
        if dec.method == 'greedy':
            tok = int(scores.argmax())
        else:
            probs = scores.double().softmax(-1)
            cdf = probs.cumsum(-1)
            tok = min(int(torch.searchsorted(cdf, torch.tensor([u * float(cdf[-1])], dtype=cdf.dtype, device=cdf.device))),
                      cdf.numel() - 1)
            if probs[tok] == 0:                                    # only possible at u = 0: first token with mass
                tok = int(torch.nonzero(probs > 0)[0])
    s.ids.append(tok)
    s.chosen_lp.append(float(lp[tok]))
    return tok


def run(adapter, plan: Plan, lock, extra_fns=None, archs=None):
    """Generator of events: ('start', {...}), ('step', {...}) per position, ('done', {...}). Lock taken per forward.

    ``extra_fns`` adds streams (verification only, e.g. an identity splice); ``archs`` restricts the SAE streams."""
    fns = adapter.sae_fns()
    if archs is not None:
        fns = {a: f for a, f in fns.items() if a in archs}
    streams = [Stream('original', None)] + [Stream(a, f) for a, f in fns.items()] + \
              [Stream(n, f) for n, f in (extra_fns or {}).items()]
    decode = adapter.decode
    t0 = time.perf_counter()
    for s in streams:
        s.cache = adapter.new_cache()
        with lock:
            s.logits = adapter.forward(plan.ids, s.cache, s.fn, prefill=True)
            s.offset = getattr(adapter, 'last_offset', 0.0)
    t_prefill = time.perf_counter() - t0
    yield 'start', {'n_prompt': plan.n_prompt, 'budget': plan.budget, 'requested': plan.requested,
                    'context_cut': plan.context_cut, 'streams': [s.name for s in streams],
                    'decoding': plan.decoding.as_dict(), 'prefill_ms': round(1000 * t_prefill, 1)}
    us = uniforms(plan.decoding, plan.budget)
    t1 = time.perf_counter()
    for i in range(plan.budget):
        deltas = {}
        for s in streams:
            if s.stop:
                continue
            tok = _choose(s, plan, us[i])
            new_text = decode(s.ids)
            k = 0                                                  # common prefix (a multi-byte char may complete)
            while k < min(len(new_text), len(s.text)) and new_text[k] == s.text[k]:
                k += 1
            deltas[s.name] = {'at': k, 'text': new_text[k:]}
            s.text = new_text
            if tok == adapter.eos:
                s.stop = 'eos'
            elif len(s.ids) == plan.budget:
                s.stop = 'context_limit' if plan.context_cut else 'length'
            else:
                with lock:
                    s.logits = adapter.forward([tok], s.cache, s.fn, prefill=False)
                    s.offset = getattr(adapter, 'last_offset', 0.0)
        yield 'step', {'i': i, 'deltas': deltas}
        if all(s.stop for s in streams):
            break
    t_decode = time.perf_counter() - t1
    for s in streams:
        s.cache = s.logits = None
    n_tok = sum(len(s.ids) for s in streams)
    yield 'done', {'streams': streams, 'prefill_ms': round(1000 * t_prefill, 1),
                   'decode_ms': round(1000 * t_decode, 1),
                   'ms_per_token': round(1000 * t_decode / max(1, n_tok - len(streams)), 2)}


# --------------------------------------------------------------------------------------------- metrics
def repeated_ngram_rate(ids, n=4):
    """Share of n-grams in the continuation that already occurred earlier in it (0 = no repetition)."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    if not grams:
        return None
    seen, rep = set(), 0
    for g in grams:
        rep += g in seen
        seen.add(g)
    return rep / len(grams)


def free_running(streams):
    orig = next(s for s in streams if s.name == 'original')
    out = {}
    for s in streams:
        k = 0
        while k < min(len(s.ids), len(orig.ids)) and s.ids[k] == orig.ids[k]:
            k += 1
        out[s.name] = {'n_generated': len(s.ids), 'stop': s.stop, 'identical_prefix': k,
                       'identical_all': s.ids == orig.ids, 'repeated_4gram_rate': repeated_ngram_rate(s.ids)}
    return out


def teacher_forced(adapter, plan: Plan, orig_ids, lock, archs):
    """Metrics of each SAE model on the original model's continuation (same prefixes for every model).

    Positions p = n_prompt .. T-2 predict the generated tokens; KL(p_original || p_SAE) and top-1 agreement are
    averaged over them; NLL increase = mean over them of log p_original(t) - log p_SAE(t) for the original's token t.
    Reconstruction metrics (cosine, normalized error, L0) over every replaced position of prompt + continuation."""
    from src.evaluation import faithfulness_metrics as fm
    if not orig_ids:
        return {}
    seq = plan.ids + orig_ids
    first = len(plan.ids) - 1
    tgt = torch.tensor(seq[first + 1:], device=adapter.device)
    fns = adapter.sae_fns()
    with lock:
        lo = adapter.teacher_forced(seq, None, first).double()
        x = adapter.activations(seq)
    out = {}
    for a in archs:
        with lock:
            ls = adapter.teacher_forced(seq, fns[a], first).double()
            x_hat, l0 = adapter.reconstruct(a, x)
        po = lo.exp()
        rec = fm.reconstruction_metrics(x.double().cpu(), x_hat.double().cpu(), l0.cpu())
        nll_o = -lo.gather(1, tgt[:, None])[:, 0]
        nll_s = -ls.gather(1, tgt[:, None])[:, 0]
        out[a] = {
            'n_positions': int(tgt.numel()),
            'kl': float((po * (lo - ls)).sum(-1).mean()),
            'kl_first': float((po[0] * (lo[0] - ls[0])).sum()),
            'top1_agreement': float((ls.argmax(-1) == lo.argmax(-1)).double().mean()),
            'nll_increase': float((nll_s - nll_o).mean()),
            'cosine': rec['cosine'], 'normalized_error': rec['relative_sq_error'], 'l0': rec['l0'],
        }
    return out


def summary(adapter, plan: Plan, done, lock):
    """Final payload: text, stop reason and free-running metrics per stream; teacher-forced metrics per SAE; timing."""
    streams = done['streams']
    orig = next(s for s in streams if s.name == 'original')
    t0 = time.perf_counter()
    tf = teacher_forced(adapter, plan, orig.ids, lock, [s.name for s in streams if s.name in lv.ARCHS])
    fr = free_running(streams)
    return {
        'model': plan.key, 'n_prompt': plan.n_prompt, 'requested': plan.requested, 'budget': plan.budget,
        'context_cut': plan.context_cut, 'limit': LIMIT[plan.key], 'decoding': plan.decoding.as_dict(),
        'streams': {s.name: {'text': s.text, **fr[s.name]} for s in streams},
        'teacher_forced': tf,
        'timing': {'prefill_ms': done['prefill_ms'], 'decode_ms': done['decode_ms'], 'ms_per_token': done['ms_per_token'],
                   'metrics_ms': round(1000 * (time.perf_counter() - t0), 1)},
    }
