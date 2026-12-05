#!/usr/bin/env python3
"""Record verified backend outputs for the RECORDED fallback mode (plan §10.4), then check that they reproduce.

Run from the repository root with the isolated venv, after verify.py has passed:
    python -m splice_lab.backend.record_fallback

Prompts:
* The site's default prompt, so the page opens the same way in both modes.
* Three OWT validation documents chosen by rule, never by hand: the documents at the 10th, 50th and 90th percentile of
  per-document KL for the L8 base TopK seed-42 SAE. They are taken from the Phase-0 validation set, already used for
  verification; no test row is read. A document is used only if its decoded text re-tokenises to the same ids, so
  the recorded output equals what the live backend returns for the displayed text. Otherwise the nearest document
  in KL rank that does round-trip is used, and the substitution is recorded.

Writes splice_lab/data/fallback/index.json and one JSON file per (prompt, SAE). Refuses to run unless the
verification report passed for the current code.
"""
from __future__ import annotations

import json
import shutil
import time

from splice_lab.backend.config import FALLBACK_DIR, artifact_root
from splice_lab.backend.service import SpliceService, verification_status
from splice_lab.backend.verify import load_owt_validation

DEFAULT_PROMPT = 'The capital of France is Paris, and the capital of Germany is'   # = DEFAULT_PROMPT in frontend/src/lib/state.tsx
RANK_SAE = 'L8/base/topk/s42'
POSITIONS = 'all_non_bos'
N_RANDOM, TOP_K = 8, 10
TOL = 1e-6


def sae_ids(svc):
    ids = [i for i in svc.catalog if i.endswith('/s42') and (i.split('/')[1] == 'base' or i.split('/')[2] == 'topk')]
    return sorted(ids, key=lambda i: (int(i.split('/')[0][1:]), i))


def close(a, b, path=''):
    """Recursive comparison: numbers within TOL, everything else equal. Timing fields are ignored."""
    if isinstance(a, dict):
        return all(close(a[k], b[k], f'{path}.{k}') for k in a if k not in ('elapsed_ms',))
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y, path) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= TOL
    return a == b


def main():
    svc = SpliceService()
    ok, info = verification_status(svc.code_hash)
    if not ok:
        raise SystemExit(f'refusing to record: backend not verified ({info})')
    seqs, _ = load_owt_validation(artifact_root())
    tok = svc.model.tokenizer

    kl = []
    for i, s in enumerate(seqs):
        r = svc.splice_ids(s, RANK_SAE, POSITIONS, n_random=1, top_k=1)
        kl.append((r['prompt']['sae']['kl_mean'], i))
    kl.sort()
    prompts = [{'id': 'default', 'text': DEFAULT_PROMPT, 'rule': 'Default prompt'}]
    for q in (10, 50, 90):
        k = round(q / 100 * (len(kl) - 1))
        for off in sorted(range(-len(kl), len(kl)), key=abs):
            j = k + off
            if not 0 <= j < len(kl):
                continue
            idx = kl[j][1]
            text = tok.decode(seqs[idx][1:].tolist())
            if svc.tokenize(text).tolist() == seqs[idx].tolist():
                prompts.append({'id': f'owt_val_p{q}', 'text': text,
                                'rule': f'OWT validation doc at p{q} of {RANK_SAE} KL',
                                'doc_index': idx, 'kl_rank': j, 'target_rank': k, 'substituted': off != 0,
                                'rank_sae_kl': kl[j][0]})
                break

    if FALLBACK_DIR.exists():
        shutil.rmtree(FALLBACK_DIR)
    FALLBACK_DIR.mkdir(parents=True)
    ids = sae_ids(svc)
    files = {}
    for p in prompts:
        for sid in ids:
            r = svc.splice(p['text'], sid, POSITIONS, N_RANDOM, TOP_K)
            r['verification'] = info
            name = f"{p['id']}__{sid.replace('/', '_')}.json"
            (FALLBACK_DIR / name).write_text(json.dumps(r, separators=(',', ':')) + '\n')
            files[f"{p['id']}|{sid}|{POSITIONS}"] = name

    # reproduction check: every recording must equal a fresh live computation
    bad = []
    for key, name in files.items():
        pid, sid, pos = key.split('|')
        text = next(p['text'] for p in prompts if p['id'] == pid)
        rec = json.loads((FALLBACK_DIR / name).read_text())
        rec.pop('verification')
        if not close(rec, svc.splice(text, sid, pos, N_RANDOM, TOP_K)):
            bad.append(key)
    index = {'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'code_hash': svc.code_hash,
             'verification': info, 'positions': POSITIONS, 'n_random': N_RANDOM, 'prompts': prompts, 'sae_ids': ids,
             'files': files, 'reproduced': not bad, 'reproduction_tolerance': TOL, 'not_reproduced': bad}
    (FALLBACK_DIR / 'index.json').write_text(json.dumps(index, indent=1) + '\n')
    print(f'recorded {len(files)} outputs ({len(prompts)} prompts x {len(ids)} SAEs); reproduced: {not bad}')
    if bad:
        raise SystemExit(f'{len(bad)} recordings did not reproduce: {bad[:5]}')


if __name__ == '__main__':
    main()
