#!/usr/bin/env python3
"""POST HOC (not pre-registered): higher-resolution document bootstrap of XB_H1 for the XB primary arm and the A4
128-token arm (manuscript revision, 2026-12-01).

The frozen analysis (03_matched_splicing_analysis.py) used NB = 1,000 resamples and p = min(1, 2*min(tail) + 1/NB), so
the smallest attainable p is 0.001 and Holm over the 159-cell GPT-2 families cannot fall below 0.159. This script repeats
exactly the same statistic, resampling unit (document), pairing (one resample matrix per run, shared by every SAE of the
run) and Holm families (model, corpus, context) with NB = 200,000 and a fixed seed. It imports the frozen analysis module
unchanged (per_doc_table, holm).

Gate: with NB = 1,000 and seed 0 it first reproduces the frozen p_boot of every cell (to 1e-12, i.e. exactly up to CSV float round-trip) and the frozen interval
bounds to 1e-9, and stops otherwise.

Inputs (read only): results/cross_model/xb_matched_splicing/{runs,a4_ctx128/runs}/<run>/per_doc.csv[.gz] for the runs
listed in each tree's frozen h1_by_sae.csv. Compressed inputs are verified against per_doc.csv.sha256.
Outputs (refuses to overwrite): results/cross_model/posthoc_xb_highres_bootstrap/
Run (repository root): python scripts/cross_model/26_posthoc_xb_highres_bootstrap.py
"""
import gzip
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
XB = REPO / 'results/cross_model/xb_matched_splicing'
OUT = REPO / 'results/cross_model/posthoc_xb_highres_bootstrap'
TREES = {'primary_1024': (XB / 'runs', XB / 'analysis_v1/h1_by_sae.csv'),
         'a4_ctx128': (XB / 'a4_ctx128/runs', XB / 'a4_ctx128/analysis_a4/h1_by_sae.csv')}
NB_HR, SEED_HR, CHUNK = 200_000, 20261201, 10_000
NB_ORIG, SEED_ORIG = 1000, 0


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_frozen_module():
    spec = importlib.util.spec_from_file_location('xb03', REPO / 'scripts/cross_model/03_matched_splicing_analysis.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert (m.NB, m.SEED) == (NB_ORIG, SEED_ORIG), 'frozen constants changed'
    return m


def read_per_doc(run_dir):
    plain, gz = run_dir / 'per_doc.csv', run_dir / 'per_doc.csv.gz'
    if plain.exists():
        return pd.read_csv(plain), sha256_file(plain), 'per_doc.csv'
    raw = gzip.decompress(gz.read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    expected = (run_dir / 'per_doc.csv.sha256').read_text().split()[0]
    if digest != expected:
        raise SystemExit(f'{gz}: uncompressed SHA-256 {digest} != committed {expected}')
    from io import BytesIO
    return pd.read_csv(BytesIO(raw)), digest, 'per_doc.csv.gz (uncompressed hash)'


def counts_matrix(idx, n):
    nb = idx.shape[0]
    flat = (np.arange(nb)[:, None] * n + idx).ravel()
    return np.bincount(flat, minlength=nb * n).reshape(nb, n).astype(np.float64)


def p_formula(le, ge, nb):
    return np.minimum(1.0, 2 * np.minimum(le, ge) / nb + 1 / nb)


def main():
    if OUT.exists() and any(OUT.glob('*.csv')):
        raise SystemExit(f'{OUT} already holds results; refusing to overwrite')
    A = load_frozen_module()
    t0 = time.time()
    rows, repro, hashes = [], [], {}
    for tree, (runs_dir, frozen_csv) in TREES.items():
        F = pd.read_csv(frozen_csv)
        hashes[str(frozen_csv.relative_to(REPO))] = sha256_file(frozen_csv)
        for run in sorted(F.run.unique()):
            df, digest, kind = read_per_doc(runs_dir / run)
            hashes[f'{(runs_dir / run).relative_to(REPO)}/{kind}'] = digest
            w = A.per_doc_table(df)
            ranks = np.sort(w['rank'].unique())
            n = len(ranks)
            keys, cols = [], []
            for (L, sid, seed), g in w.groupby(['layer', 'sae_id', 'seed']):
                g = g.set_index('rank').loc[ranks].reset_index()
                keys.append((int(L), sid, int(seed), g.family.iloc[0]))
                cols.append(((g.ce_new_sum - g.ce_rand_sum) / g.n_pred).to_numpy())
            Dm = np.stack(cols, 1)                                     # n_docs x n_sae
            mean_d = Dm.mean(0)
            # Gate: reproduce the frozen 1,000-resample analysis exactly.
            idx0 = np.random.default_rng(SEED_ORIG).integers(0, n, size=(NB_ORIG, n))
            dm0 = np.stack([Dm[i].mean(0) for i in idx0])              # same arithmetic as the frozen script
            p0 = p_formula((dm0 <= 0).sum(0), (dm0 >= 0).sum(0), NB_ORIG)
            lo0, hi0 = np.quantile(dm0, [0.025, 0.975], axis=0)
            # High resolution: same pairing (one matrix per run, seed re-created per run), counts x values.
            rng = np.random.default_rng(SEED_HR)
            le = np.zeros(len(keys))
            ge = np.zeros(len(keys))
            allm = np.empty((NB_HR, len(keys)), dtype=np.float64)
            for s in range(0, NB_HR, CHUNK):
                idx = rng.integers(0, n, size=(CHUNK, n))
                m = counts_matrix(idx, n) @ Dm / n
                allm[s:s + CHUNK] = m
                le += (m <= 0).sum(0)
                ge += (m >= 0).sum(0)
            p_hr = p_formula(le, ge, NB_HR)
            lo_hr, hi_hr = np.quantile(allm, [0.025, 0.975], axis=0)
            del allm
            fr = F[F.run == run].set_index(['layer', 'sae_id', 'seed'])
            for k, (L, sid, seed, fam) in enumerate(keys):
                f = fr.loc[(L, sid, seed)]
                ok = abs(f.p_boot - p0[k]) < 1e-12 and abs(f.ci_lo - lo0[k]) < 1e-9 and abs(f.ci_hi - hi0[k]) < 1e-9
                repro.append(dict(tree=tree, run=run, layer=L, sae_id=sid, seed=seed, p_frozen=f.p_boot,
                                  p_reproduced=p0[k], ci_lo_frozen=f.ci_lo, ci_lo_reproduced=lo0[k],
                                  ci_hi_frozen=f.ci_hi, ci_hi_reproduced=hi0[k], match=bool(ok)))
                v_hr = 'supported' if lo_hr[k] > 0 else ('contradicted' if hi_hr[k] < 0 else 'inconclusive')
                rows.append(dict(tree=tree, run=run, model=f.model, corpus=f.corpus, context=f.context, layer=L,
                                 family=fam, sae_id=sid, seed=seed, n_docs=n, mean_d=mean_d[k],
                                 ci_lo_nb1000=f.ci_lo, ci_hi_nb1000=f.ci_hi, p_nb1000=f.p_boot,
                                 p_holm_nb1000=f.p_holm, holm_supported_nb1000=bool(f.holm_supported),
                                 verdict_nb1000=f.verdict, ci_lo_nb200k=lo_hr[k], ci_hi_nb200k=hi_hr[k],
                                 n_le0=int(le[k]), n_ge0=int(ge[k]), p_nb200k=p_hr[k], verdict_nb200k=v_hr))
            print(f'{tree} {run}: {len(keys)} SAEs, {n} docs, {time.time() - t0:.0f}s', flush=True)
    R = pd.DataFrame(repro)
    if not R.match.all():
        OUT.mkdir(parents=True, exist_ok=True)
        R.to_csv(OUT / 'reproduction_check_FAILED.csv', index=False)
        raise SystemExit(f'reproduction gate failed for {int((~R.match).sum())} cells; see reproduction_check_FAILED.csv')
    H = pd.DataFrame(rows)
    H['p_holm_nb200k'] = H.groupby(['tree', 'model', 'corpus', 'context'])['p_nb200k'].transform(
        lambda p: A.holm(p.to_numpy()))
    H['holm_supported_nb200k'] = (H.p_holm_nb200k < 0.05) & (H.mean_d > 0)
    H['holm_contradicted_nb200k'] = (H.p_holm_nb200k < 0.05) & (H.mean_d < 0)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / 'reproduction_check.csv', index=False)
    H.to_csv(OUT / 'h1_highres_by_sae.csv', index=False)
    fam = []
    for (tree, model, corpus, context), g in H.groupby(['tree', 'model', 'corpus', 'context']):
        fam.append(dict(tree=tree, model=model, corpus=corpus, context=context, n_cells=len(g),
                        holm_supported_nb1000=int(g.holm_supported_nb1000.sum()),
                        holm_supported_nb200k=int(g.holm_supported_nb200k.sum()),
                        holm_contradicted_nb200k=int(g.holm_contradicted_nb200k.sum()),
                        supported_ci_nb1000=int((g.verdict_nb1000 == 'supported').sum()),
                        supported_ci_nb200k=int((g.verdict_nb200k == 'supported').sum()),
                        contradicted_ci_nb1000=int((g.verdict_nb1000 == 'contradicted').sum()),
                        contradicted_ci_nb200k=int((g.verdict_nb200k == 'contradicted').sum()),
                        ci_verdict_changes=int((g.verdict_nb1000 != g.verdict_nb200k).sum()),
                        min_p_holm_nb200k=float(g.p_holm_nb200k.min())))
    summary = dict(status='COMPLETED', evidence='exploratory, post hoc sensitivity analysis (not pre-registered)',
                   nb=NB_HR, seed=SEED_HR, chunk=CHUNK,
                   p_formula='p = min(1, 2*min(P(d*<=0), P(d*>=0)) + 1/NB); 95% percentile interval',
                   min_attainable_p=1 / NB_HR, min_attainable_p_nb1000=1 / NB_ORIG,
                   min_holm_adjusted_p_159_cells=159 / NB_HR,
                   holm_families='(tree, model, corpus, context), as frozen',
                   resampling_unit='document; one resample matrix per run shared by all SAEs of the run (paired)',
                   reproduction_gate=f'{int(R.match.sum())}/{len(R)} cells reproduce the frozen p and CI exactly',
                   families=fam, input_sha256=hashes,
                   script_sha256=sha256_file(Path(__file__)),
                   frozen_module_sha256=sha256_file(REPO / 'scripts/cross_model/03_matched_splicing_analysis.py'),
                   runtime_s=round(time.time() - t0, 1))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(pd.DataFrame(fam).to_string())
    print(summary['reproduction_gate'])


if __name__ == '__main__':
    sys.exit(main())
