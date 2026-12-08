"""Whitelist of SAE checkpoints served by the Splice Lab (built from docs/checkpoint_registry.csv).

Only creditable, OWT-L0-matched checkpoints at the approved layers are served:
* base:        in-house uninterrupted SAEs (L1, L3, L8, L11; ReLU / TopK / JumpReLU; seeds 42, 1042, 2042)
* scaled:      R2 data-scaled SAEs (L1, L8, L11; TopK / BatchTopK / ReLU; width 12,288)
* kl_finetune / mse_control: R4 output-KL fine-tune of R2 TopK and its MSE-only control (L8, L11)
* owt_only / method_a / output_kl: IMP-L fine-tunes of the base SAEs (L3, L8). Output-KL ReLU and JumpReLU at L8
  failed the pre-registered +-5 % L0 guard (NOT CREDITABLE, tables/t_impl_summary.tex), so they are excluded.

Excluded on purpose (not training methods in the story): R2 width ablation (topk_w3072), frozen-random-decoder
baseline, TSP fine-tunes, pilots, layer-6 historical families.

Run ``python -m splice_lab.backend.catalog`` from the repository root to rebuild ``splice_lab/data/catalog.json``.
"""
from __future__ import annotations

import json
import re
import sys

import pandas as pd

from splice_lab.backend.config import CATALOG_JSON, LAYERS, REPO, artifact_root

SEEDS = (42, 1042, 2042)

METHODS = {
    'base': {
        'label': 'Base SAE',
        'detail': 'In-house SAE, width 3,072, 101,600 OWT training tokens, target L0 128',
        'reference': 'results/openwebtext/spliced_evaluation/per_run.csv',
        'licence': 'OWT-only checkpoint (cleared)',
    },
    'scaled': {
        'label': 'Data-scaled (R2)',
        'detail': 'Width 12,288, about 100M OWT tokens, L0 128',
        'reference': 'results/openwebtext/r2_scaled_saes/ladder/ladder_layer{L}_r2_resjb.csv',
        'licence': 'OWT-only checkpoint (cleared)',
    },
    'mse_control': {
        'label': 'R4 MSE-only control',
        'detail': 'R2 TopK fine-tuned 5M OWT tokens on reconstruction only (control for the KL fine-tune)',
        'reference': 'results/openwebtext/r4_kl_finetune/ladder/ladder_layer{L}_r4.csv',
        'licence': 'OWT-only checkpoint (cleared)',
    },
    'kl_finetune': {
        'label': 'R4 output-KL fine-tune',
        'detail': 'R2 TopK fine-tuned 5M OWT tokens on reconstruction + output KL, L0 fixed at 128',
        'reference': 'results/openwebtext/r4_kl_finetune/ladder/ladder_layer{L}_r4.csv',
        'licence': 'OWT-only checkpoint (cleared)',
    },
    'owt_only': {
        'label': 'IMP-L OWT-only control',
        'detail': 'Base SAE fine-tuned 500 steps on OWT reconstruction only (control for Method A)',
        'reference': 'results/geometry_of_truth/multilayer_finetune/per_sae_layer{L}.csv',
        'licence': 'IMP-L family (local use only)',
    },
    'method_a': {
        'label': 'Method A (truth statements)',
        'detail': 'Base SAE fine-tuned 500 steps on GoT group-A truth-statement reconstruction with OWT replay',
        'reference': 'results/geometry_of_truth/multilayer_finetune/per_sae_layer{L}.csv',
        'licence': 'Fine-tuned on GoT statements: held back from redistribution (local use only)',
    },
    'output_kl': {
        'label': 'IMP-L output-KL fine-tune',
        'detail': 'Base SAE fine-tuned 500 steps with Method A loss plus output KL',
        'reference': 'results/geometry_of_truth/multilayer_finetune/per_sae_layer{L}.csv',
        'licence': 'Fine-tuned on GoT statements: held back from redistribution (local use only)',
    },
}

ARCH_LABEL = {'relu': 'ReLU', 'topk': 'TopK', 'jumprelu': 'JumpReLU', 'batchtopk': 'BatchTopK'}


def _entry(row, method, arch, seed, layer):
    return {
        'sae_id': f'L{layer}/{method}/{arch}/s{seed}',
        'layer': layer, 'method': method, 'architecture': arch, 'seed': seed,
        'd_sae': int(row.d_sae), 'path': row.path, 'sha256': row.sha256, 'size_bytes': int(row.size_bytes),
        'registry_family': row.family, 'registry_status': row.status,
        'reference': METHODS[method]['reference'].format(L=layer),
    }


def build(registry=REPO / 'docs/checkpoint_registry.csv'):
    r = pd.read_csv(registry)
    r = r[r.layer.isin(LAYERS)].copy()
    r['layer'] = r.layer.astype(int)
    out = []
    # base
    for row in r[r.family == 'owt_uninterrupted'].itertuples():
        if row.architecture in ('relu', 'topk', 'jumprelu') and int(row.seed) in SEEDS:
            out.append(_entry(row, 'base', row.architecture, int(row.seed), row.layer))
    # R2 scaled
    for row in r[r.family == 'owt_r2_scaled'].itertuples():
        m = re.search(r'/layer_\d+/(topk|batchtopk|relu)_seed(\d+)/checkpoint_final\.pt$', row.path)
        if m:
            out.append(_entry(row, 'scaled', m.group(1), int(m.group(2)), row.layer))
    # R4
    for row in r[r.family == 'owt_r4_kl_finetune'].itertuples():
        m = re.search(r'/layer_\d+/(kl|mse)_topk_seed(\d+)/checkpoint\.pt$', row.path)
        if m:
            out.append(_entry(row, {'kl': 'kl_finetune', 'mse': 'mse_control'}[m.group(1)], 'topk', int(m.group(2)),
                              row.layer))
    # IMP-L
    for row in r[r.family == 'got_multilayer_finetune'].itertuples():
        m = re.search(r'/layer_(\d+)/(relu|topk|jumprelu)_(owt_only|method_a|kl)_seed(\d+)/finetuned_checkpoint\.pt$',
                      row.path)
        if not m:
            continue
        arch, arm = m.group(2), m.group(3)
        method = {'kl': 'output_kl'}.get(arm, arm)
        if method == 'output_kl' and row.layer == 8 and arch in ('relu', 'jumprelu'):
            continue          # NOT CREDITABLE: L0 guard failed
        out.append(_entry(row, method, arch, int(m.group(4)), row.layer))
    out.sort(key=lambda e: (e['layer'], list(METHODS).index(e['method']), e['architecture'], e['seed']))
    ids = [e['sae_id'] for e in out]
    assert len(ids) == len(set(ids)), 'duplicate sae_id'
    return out


def check_files(entries, root=None):
    root = root or artifact_root()
    missing = [e['path'] for e in entries if not (root / e['path']).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} catalog checkpoints missing under {root}: {missing[:3]}')


def write(path=CATALOG_JSON):
    entries = build()
    check_files(entries)
    doc = {'methods': METHODS, 'architectures': ARCH_LABEL, 'layers': list(LAYERS), 'entries': entries}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + '\n')
    return doc


def load(path=CATALOG_JSON):
    return json.loads(path.read_text())


if __name__ == '__main__':
    d = write()
    from collections import Counter
    c = Counter((e['layer'], e['method']) for e in d['entries'])
    for k in sorted(c):
        print(k, c[k])
    print('total', len(d['entries']), '->', CATALOG_JSON.relative_to(REPO), file=sys.stderr)
