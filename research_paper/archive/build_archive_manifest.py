"""Build the checkpoint-archive inventory from committed records (no checkpoint is read; no network access).

Inputs (committed): docs/checkpoint_registry.csv; docs/backups/2026-11-13_checkpoint_manifest.csv;
results/geometry_of_truth/{tsp_multifamily,tsp_kl_factorial}/ledger.csv (lost TI-2 / TI-4 checkpoints);
results/shared/m5_confirmatory_test/m5_rows.csv (experiment mapping check).
Outputs (this folder): CHECKPOINT_MANIFEST.csv, SHA256SUMS.txt (EXPECTED hashes, not re-verified),
EXPERIMENT_CHECKPOINT_MAPPING.csv, tier_summary.csv.
Run from the repository root: python research_paper/archive/build_archive_manifest.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
VERIFY_NOTE = ('historical: matched registry SHA-256 on 2026-11-23 (recovery check, both EBS volumes); '
               'not re-verified since; files not accessible from the 2026-12-01 workstation')
LOC = 'AWS EC2 replacement instance root EBS, ~/sae-project/fall-2026-group4/<path> (last documented 2026-11-23)'

# family -> (tier, experiment ids, manuscript use)
FAMILY = {
    'owt_uninterrupted': (1, 'OWT-108; Phase-0; M0; M2; RLM-RP; M4; R5; PCA-CM; M5 (base arms)', 'Findings 1-3; Finding 4 baseline'),
    'owt_r2_scaled': (1, 'R2; M5; PCA-CM; PCA-CM-T; XB/A4; XT-G; X0; SIL; dead-latent audit', 'Finding 4; Findings 1-2 (cross-model arms)'),
    'owt_r4_kl_finetune': (1, 'R4; M5 (K1-K4)', 'Finding 4 (behaviour-targeted training)'),
    'got_multilayer_finetune': (1, 'IMP-L (Method A, OWT-only, output-KL at layers 3, 8, 9); E3', 'Finding 4 (truth-focused fine-tuning)'),
    'got_tspr_replication': (1, 'TSP-R Phase 1; XF fresh-city test', 'Finding 4 (truth-subspace penalty)'),
    'owt_r2_tspr_base': (1, 'TSP-R base seeds 3042-7042', 'Finding 4 (truth-subspace penalty)'),
    'ti1_tsp_generalisation': (2, 'TI-1 (TSP across layers and SAE types)', 'Appendix F'),
    'e1_task_l0_matched_topk': (2, 'E1 (TopK at task-matched L0)', 'Appendix C; architecture caveat (Sec. 5.2)'),
    'owt_r2_scaled_intermediate': (2, 'X0 token exposure (10M/25M/50M checkpoints)', 'Appendix F'),
    'owt_sweep_1000': (2, '1,000-step sparsity sweep (L0 elasticity adjustment)', 'Appendix A'),
    'owt_resume_layer6': (2, 'layer-6 base SAEs (Method A layer 6, clamp test)', 'Appendix D (layer-6 clamp); Appendix A'),
}
TIER3 = 'historical, pilot, smoke, superseded or exploratory; not used as manuscript evidence'


def main():
    R = pd.read_csv(ROOT / 'docs/checkpoint_registry.csv')
    B = pd.read_csv(ROOT / 'docs/backups/2026-11-13_checkpoint_manifest.csv')
    rows = []
    for r in R.itertuples():
        tier, exp, use = FAMILY.get(r.family, (3, r.procedure if isinstance(r.procedure, str) else r.family, TIER3))
        dup = R[(R.sha256 == r.sha256) & (R.path != r.path)]
        rows.append(dict(
            checkpoint_id=f'C{r.Index:04d}', release_tier=tier, family=r.family, registry_status=r.status,
            experiment=exp, manuscript_use=use, architecture=r.architecture, layer=r.layer, d_in=r.d_in,
            d_sae=r.d_sae, target_l0=r.target_l0, seed=r.seed, step=r.step, original_path=r.path,
            size_bytes=r.size_bytes, sha256_expected=r.sha256, hash_source='docs/checkpoint_registry.csv',
            hash_verification=VERIFY_NOTE, in_2026_11_13_backup=bool(r.sha256 in set(B.sha256)),
            last_known_location=LOC,
            availability_category='6 availability not established (last hash-verified 2026-11-23)',
            byte_identical_duplicate_of=(dup.path.iloc[0] if len(dup) else '')))
    for f, exp in (('results/geometry_of_truth/tsp_multifamily/ledger.csv', 'TI-2 TSP-MF'),
                   ('results/geometry_of_truth/tsp_kl_factorial/ledger.csv', 'TI-4 TSP x KL')):
        L = pd.read_csv(ROOT / f)
        for i, r in enumerate(L.itertuples()):
            rows.append(dict(
                checkpoint_id=f'L{exp[:4].replace("-", "")}{i:02d}', release_tier=3, family=exp, registry_status='LOST',
                experiment=exp, manuscript_use='not used (PROVENANCE-LIMITED, D57)', architecture='topk', layer=8,
                d_in=768, d_sae='', target_l0=128, seed=r.seed, step='', original_path=r.checkpoint, size_bytes='',
                sha256_expected=r.sha256, hash_source=f, hash_verification='historical only',
                in_2026_11_13_backup=False, last_known_location='EC2 instance storage /mnt/scratch (lost 2026-11-22)',
                availability_category='5 known missing', byte_identical_duplicate_of=''))
    M = pd.DataFrame(rows)
    M.to_csv(OUT / 'CHECKPOINT_MANIFEST.csv', index=False)
    reg = M[M.availability_category.str.startswith('6')]
    with open(OUT / 'SHA256SUMS.txt', 'w', newline='\n', encoding='utf-8') as fh:
        fh.write('# EXPECTED SHA-256 values from docs/checkpoint_registry.csv (sha256sum format, paths relative to the\n'
                 '# repository root on the training machine). Historical: matched on 2026-11-23; NOT re-verified on\n'
                 '# 2026-12-01. Regenerate SHA256SUMS from the actual files before upload.\n')
        for r in reg.sort_values(['release_tier', 'original_path']).itertuples():
            fh.write(f'{r.sha256_expected}  {r.original_path}\n')
    mp = (M.groupby(['release_tier', 'family', 'experiment', 'manuscript_use', 'registry_status'])
          .agg(n_checkpoints=('checkpoint_id', 'size'), size_bytes=('size_bytes', lambda s: pd.to_numeric(s).sum()))
          .reset_index().sort_values(['release_tier', 'family']))
    m5 = pd.read_csv(ROOT / 'results/shared/m5_confirmatory_test/m5_rows.csv')
    mp['m5_test_rows_mapped'] = mp.family.map(R[R.sha256.isin(m5.checkpoint_sha256)].family.value_counts()).fillna(0).astype(int)
    mp.to_csv(OUT / 'EXPERIMENT_CHECKPOINT_MAPPING.csv', index=False)
    T = (M.assign(sz=pd.to_numeric(M.size_bytes))
         .groupby('release_tier')
         .agg(checkpoints=('checkpoint_id', 'size'),
              registered=('availability_category', lambda s: int(s.str.startswith('6').sum())),
              known_missing=('availability_category', lambda s: int(s.str.startswith('5').sum())),
              in_backup=('in_2026_11_13_backup', 'sum'),
              measured_size_gb=('sz', lambda s: round(s.sum() / 1e9, 2)))
         .reset_index())
    T['available_now'] = 0
    T['independently_verified_now'] = 0
    T.to_csv(OUT / 'tier_summary.csv', index=False)
    print(T.to_string())
    print('registry rows', len(R), 'unique sha', R.sha256.nunique(), 'm5 rows mapped', int(R.sha256.isin(m5.checkpoint_sha256).sum()))


if __name__ == '__main__':
    main()
