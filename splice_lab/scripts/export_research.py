#!/usr/bin/env python3
"""Export the verified research numbers shown by the Splice Lab site and PDF to splice_lab/data/research.json.

Every number is read from a committed result file. The manuscript tables are generated from the same files by
scripts/shared/build_paper_artifacts.py. Nothing is typed by hand.

Each value is ``{"v": value, "sd": seed sd or null, "ev": evidence label, "src": result file}``. The JSON also lists
every source file with its SHA-256. Values that were never measured are absent; the site shows "Not measured".

Run from the repository root:  python splice_lab/scripts/export_research.py
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'splice_lab/data/research.json'
LAYERS = (1, 3, 8, 11)
ARCHS = ('relu', 'topk', 'jumprelu')
S = {
    'recon': 'results/openwebtext/reconstruction_evaluation/uninterrupted_protocol/all_layers_summary.csv',
    'splice': 'results/openwebtext/spliced_evaluation/per_run.csv',
    'm2': 'results/shared/m2_four_level_faithfulness/summary_by_layer_arch.csv',
    'm2_orig': 'results/shared/m2_four_level_faithfulness/original_by_layer.csv',
    'm4': 'results/repe/sae_patch_decomposition/architecture_summary.csv',
    'm0': 'results/shared/m0_within_layer_reanalysis/within_layer_regressions.csv',
    'm5': 'results/shared/m5_confirmatory_test/comparisons.csv',
    'ht': 'results/repe/repe_lm_test_evaluation/confirmatory_cells.csv',
    'r4': 'results/openwebtext/r4_kl_finetune/comparisons.csv',
    'impl_crit': 'results/geometry_of_truth/multilayer_finetune/criteria.json',
    'impl_comp': 'results/geometry_of_truth/multilayer_finetune/comparisons.csv',
    'e3': 'results/repe/e3_finetuned_causal_preservation/comparisons.csv',
    'a4': 'results/cross_model/xb_matched_splicing/a4_ctx128/runs/gpt2_owt_xm_shared_main/per_doc.csv.gz',
    'g_m6': 'results/gemma2_pile/gemma_scope_splicing/summary_by_layer.csv',
    'g_hg1': 'results/gemma2_pile/gemma_scope_splicing/h_g1.csv',
    'g_r3': 'results/gemma2_pile/r3_gemma_scope_ladder/ladder/summary_by_sae.csv',
    'g_m4': 'results/cross_model/m4_gemma_patch_decomposition/decomposition_summary.csv',
    'registry': 'docs/results_registry.md',
}
USED = set()


def read(key):
    USED.add(S[key])
    p = REPO / S[key]
    return json.loads(p.read_text()) if p.suffix == '.json' else pd.read_csv(p)


def val(v, ev, key, sd=None, **extra):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    out = {'v': round(float(v), 6), 'sd': None if sd is None or pd.isna(sd) else round(float(sd), 6), 'ev': ev,
           'src': S[key]}
    out.update(extra)
    return out


def sha256(rel):
    return hashlib.sha256((REPO / rel).read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------------- per layer (base SAEs)
def layer_matrix():
    rec, sp, m2, m2o, m4 = read('recon'), read('splice'), read('m2'), read('m2_orig'), read('m4')
    sae = sp[sp.intervention == 'sae_reconstruction']
    rnd = sp[sp.intervention == 'norm_matched_random_error']
    site = {1: ('blocks.1.hook_resid_pre|slot', 'persona slot token'), 8: ('blocks.8.hook_resid_pre|final', 'final token'),
            11: ('blocks.11.hook_resid_pre|final', 'final token')}
    out = {}
    for L in LAYERS:
        o_got = m2o[(m2o.layer == L) & (m2o.task == 'got_cities')].iloc[0]
        o_per = m2o[(m2o.layer == L) & (m2o.task == 'repe_persona')].iloc[0]
        got_informative = bool(o_got.original_logistic_auroc >= 0.70)
        row = {'hook': f'blocks.{L}.hook_resid_pre',
               'got_original_auroc': val(o_got.original_logistic_auroc, 'validation', 'm2_orig'),
               'persona_original_auroc': val(o_per.original_logistic_auroc, 'validation', 'm2_orig'),
               'got_informative': got_informative,
               'causal_site': site[L][1] if L in site else None, 'arch': {}}
        for a in ARCHS:
            r = rec[(rec.layer == L) & (rec.architecture == a)].iloc[0]
            s = sae[(sae.layer == L) & (sae.architecture == a)].sort_values('seed')
            n = rnd[(rnd.layer == L) & (rnd.architecture == a)].sort_values('seed')
            ratio = s.owt__delta_ce.to_numpy() / n.owt__delta_ce.to_numpy()
            g = m2[(m2.task == 'got_cities') & (m2.layer == L) & (m2.architecture == a)].iloc[0]
            p = m2[(m2.task == 'repe_persona') & (m2.layer == L) & (m2.architecture == a)].iloc[0]
            info_ev = 'validation' if got_informative else 'descriptive'
            cell = {
                'ev': val(r.ev_mean, 'test', 'recon', r.ev_sd),
                'nmse': val(r.nmse_mean, 'test', 'recon', r.nmse_sd),
                'l0': val(r.l0_mean, 'test', 'recon', r.l0_sd),
                'delta_ce': val(s.owt__delta_ce.mean(), 'validation', 'splice', s.owt__delta_ce.std(ddof=1)),
                'kl': val(s.owt__kl_mean.mean(), 'validation', 'splice', s.owt__kl_mean.std(ddof=1)),
                'top1': val(s.owt__top1_agreement.mean(), 'validation', 'splice', s.owt__top1_agreement.std(ddof=1)),
                'delta_ce_random': val(n.owt__delta_ce.mean(), 'validation', 'splice', n.owt__delta_ce.std(ddof=1)),
                'damage_ratio': val(ratio.mean(), 'validation', 'splice', ratio.std(ddof=1),
                                    min=round(float(ratio.min()), 4), max=round(float(ratio.max()), 4)),
                'got_refit_gap': val(g.refit_logistic_gap_mean, info_ev, 'm2', g.refit_logistic_gap_std)
                if L >= 3 else None,
                'got_frozen_gap': val(g.frozen_logistic_gap_mean, info_ev, 'm2', g.frozen_logistic_gap_std)
                if L >= 3 else None,
                'got_frozen_gap_noise': val(g.noise_frozen_logistic_gap_mean, info_ev, 'm2')
                if L >= 3 else None,
                'persona_refit_gap': val(p.refit_logistic_gap_mean, 'validation', 'm2', p.refit_logistic_gap_std),
            }
            if L in site:
                c = m4[(m4.site == site[L][0]) & (m4.architecture == a)].iloc[0]
                cell['causal_share'] = val(c.preservation_rec, 'validation', 'm4', c.preservation_rec_sd,
                                           t_full=round(float(c.T_full_mean), 4))
            row['arch'][a] = {k: v for k, v in cell.items() if v is not None}
        out[str(L)] = row
    return out


def within_layer():
    d = read('m0')
    d = d[d.holm_family.astype(str) == 'True']
    return [{'predictor': r.predictor, 'outcome': r.outcome, 'beta': round(float(r.beta), 4),
             'p_holm': round(float(r.p_holm), 4), 'ev': 'validation', 'src': S['m0']} for r in d.itertuples()]


# --------------------------------------------------------------------------------------------- reference distribution
def reference_distribution():
    """A4 ctx128 per-document distribution (512 OWT-XM docs x 3 seeds; VALIDATION, sensitivity)."""
    d = read('a4')
    d = d[(d.cond.isin(['sae', 'random'])) & d.layer.isin(LAYERS) & d.sae_id.str.split('/').str[0].isin(['old', 'r2'])]
    d = d.assign(kl=d.kl_sum / d.n_pred, dce=(d.ce_new_sum - d.ce_orig_sum) / d.n_pred, top1=d.top1_agree / d.n_pred)
    out = {}
    for (L, sid, cond), g in d.groupby(['layer', 'sae_id', 'cond']):
        fam, arch = sid.split('/')
        if arch not in ('relu', 'topk', 'jumprelu', 'batchtopk'):
            continue
        method = {'old': 'base', 'r2': 'scaled'}[fam]
        key = f'L{L}/{method}/{arch}'
        e = out.setdefault(key, {'n_docs': int(g.doc_id.nunique()), 'n_seeds': int(g.seed.nunique())})
        e[cond] = {m: {f'p{q}': round(float(np.percentile(g[m], q)), 5) for q in (10, 25, 50, 75, 90)}
                   for m in ('kl', 'dce', 'top1')}
        e[cond]['n_pred_median'] = int(g.n_pred.median())
    return {'ev': 'validation', 'label': 'VALIDATION (sensitivity arm A4, 128-token context)', 'src': S['a4'],
            'corpus': 'OWT-XM: 512 OpenWebText documents disjoint from the SAE training and evaluation data, '
                      'truncated to <= 128 tokens', 'by_sae': out}


# --------------------------------------------------------------------------------------------- training methods
CLS = {'IMPROVEMENT': 'improved', 'PRELIMINARY IMPROVEMENT': 'improved', 'NO CLEAR CHANGE': 'no_clear_change',
       'NO IMPROVEMENT': 'no_clear_change', 'REGRESSION': 'regressed', 'NOT CREDITABLE': 'not_creditable'}
MNAME = {'owt_nmse': 'OWT NMSE', 'splice_delta_ce': 'Spliced ΔCE', 'splice_kl_mean': 'Spliced KL',
         'got_cities__refit_logistic_gap': 'GoT re-fitted truth gap', 'm4__preservation_rec': 'Causal share T_rec/T_full',
         'rlm__pair_dir_cosine': 'Persona pair-direction cosine',
         'repe_persona__refit_logistic_gap': 'Persona re-fitted gap', 'preservation_rec': 'Causal share T_rec/T_full',
         'got_geographic_indep_mlp_gap_mean': 'GoT frozen-MLP truth gap',
         'got_geographic_indep_logistic_gap': 'GoT frozen-logistic truth gap',
         'got_geographic_refit_logistic_gap': 'GoT re-fitted truth gap', 'splice_owt_delta_ce': 'Spliced ΔCE',
         'splice_owt_kl': 'Spliced KL'}
PROP = {'owt_nmse': 'reconstruction', 'splice_delta_ce': 'behaviour', 'splice_kl_mean': 'behaviour',
        'got_cities__refit_logistic_gap': 'information', 'm4__preservation_rec': 'causal',
        'rlm__pair_dir_cosine': 'information', 'repe_persona__refit_logistic_gap': 'information',
        'preservation_rec': 'causal', 'got_geographic_indep_mlp_gap_mean': 'information',
        'got_geographic_indep_logistic_gap': 'information', 'got_geographic_refit_logistic_gap': 'information',
        'splice_owt_delta_ce': 'behaviour', 'splice_owt_kl': 'behaviour'}
HIGHER = {'rlm__pair_dir_cosine', 'm4__preservation_rec', 'preservation_rec'}


def row(metric, layer, arch, before, after, cls, ev, key, **extra):
    return {'metric': MNAME[metric], 'property': PROP[metric], 'higher_is_better': metric in HIGHER, 'layer': int(layer),
            'architecture': arch, 'before': round(float(before), 5), 'after': round(float(after), 5),
            'outcome': CLS[cls], 'class': cls, 'ev': ev, 'src': S[key], **extra}


def consistent(r, lower=True):
    s = np.array([r.seed42, r.seed1042, r.seed2042], float)
    return bool(((s < 0).all() if lower else (s > 0).all()) and abs(r.mean_diff) > 2 * r.sd_diff)


def methods():
    m5, ht, r4, crit, comp, e3 = read('m5'), read('ht'), read('r4'), read('impl_crit'), read('impl_comp'), read('e3')
    out = []

    # R2: data + width scaling (M5 C1, TopK 3072 -> 12288; TEST)
    rows = []
    for L in (1, 8, 11):
        for m in ('owt_nmse', 'splice_delta_ce', 'got_cities__refit_logistic_gap'):
            r = m5[(m5.comparison == 'C1') & (m5.layer == L) & (m5.metric == m)]
            if len(r):
                r = r.iloc[0]
                rows.append(row(m, L, 'topk', r.ref_mean, r.new_mean, r.cls, 'confirmed test', 'm5',
                                pct=round(float(r.improvement_pct), 1)))
    for r in ht[(ht.comparison == 'C1')].itertuples():
        fragile = r.hypothesis in ('HT1', 'HT3')
        rows.append(row(r.metric, r.layer, 'topk', r.test_ref, r.test_new,
                        'IMPROVEMENT' if r.confirmed_cell else 'NO CLEAR CHANGE',
                        'test' if fragile else 'confirmed test', 'ht', p_holm=round(float(r.test_welch_p_holm), 4),
                        note='Fragile: not supported once statement sampling is included (sensitivity S1, '
                             'results/shared/audit_sensitivity/README.md).' if fragile else None))
    out.append({'id': 'scaled', 'name': 'Scale data and width (R2)', 'layers': [1, 8, 11],
                'what': 'TopK SAE retrained on more data with 4x the latents (3,072 → 12,288) at the same L0 = 128.',
                'serves': {'before': 'base', 'after': 'scaled'}, 'rows': rows,
                'summary_key': 'Improves reconstruction and behaviour on held-out data; no detectable change in '
                               'truth information.'})

    # R4: output-KL fine-tune vs MSE-only control (M5 K1 TEST; K3 causal VALIDATION)
    rows = []
    for L in (8, 11):
        for m in ('splice_delta_ce', 'owt_nmse', 'got_cities__refit_logistic_gap'):
            r = m5[(m5.comparison == 'K1') & (m5.layer == L) & (m5.metric == m)].iloc[0]
            rows.append(row(m, L, 'topk', r.ref_mean, r.new_mean, r.cls, 'confirmed test', 'm5',
                            pct=round(float(r.improvement_pct), 1)))
        r = r4[(r4.comparison == 'K3') & (r4.layer == L)].iloc[0]
        rows.append(row('m4__preservation_rec', L, 'topk', r.ref_mean, r.new_mean, r.cls, 'validation', 'r4'))
    out.append({'id': 'kl_finetune', 'name': 'Behaviour-targeted KL fine-tune (R4)', 'layers': [8, 11],
                'what': 'Short fine-tune of the scaled TopK SAE with an added output-KL term, against an MSE-only '
                        'fine-tune on identical tokens.',
                'serves': {'before': 'mse_control', 'after': 'kl_finetune'}, 'rows': rows,
                'summary_key': 'Lowers behavioural damage; reconstruction gets slightly worse; causal share falls '
                               'at L11.'})

    # IMP-L Method A and output-KL (VALIDATION)
    for arm, name, what in (
            ('method_a', 'Truth-statement fine-tune (Method A, IMP-L)',
             'Fine-tune on OWT plus Geometry-of-Truth statements, compared with an OWT-only fine-tune of the same '
             'length.'),
            ('kl', 'Output-KL fine-tune (IMP-L)',
             'Method A plus an output-KL term on OWT and GoT statements.')):
        rows = []
        for L in (3, 8):
            for a in ARCHS:
                cr = crit[f'layer{L}_{a}']['method_a' if arm == 'method_a' else 'kl']
                guards_ok = all(cr['guards'].values())
                ref = 'owt_only' if arm == 'method_a' else 'method_a'
                for m in ('got_geographic_indep_mlp_gap_mean', 'got_geographic_indep_logistic_gap',
                          'got_geographic_refit_logistic_gap', 'splice_owt_delta_ce'):
                    r = comp[(comp.layer == L) & (comp.architecture == a) & (comp.comparison == f'{arm} - {ref}')
                             & (comp.metric == m)]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    cls = 'IMPROVEMENT' if consistent(r) else 'REGRESSION' if consistent(r, lower=False) else \
                        'NO CLEAR CHANGE'
                    if not guards_ok:
                        cls = 'NOT CREDITABLE'
                    rows.append(row(m, L, a, r.base_mean, r.arm_mean, cls, 'validation', 'impl_comp',
                                    compared_with={'owt_only': 'OWT-only fine-tune', 'method_a': 'Method A'}[ref]))
        ref = 'owt_only' if arm == 'method_a' else 'method_a'
        for r in e3[(e3.comparison == f'{arm} - {ref}') & (e3.metric == 'preservation_rec')].itertuples():
            cls = 'IMPROVEMENT' if consistent(r, lower=False) else 'REGRESSION' if consistent(r) else \
                'NO CLEAR CHANGE'
            if not all(crit[f'layer8_{r.architecture}']['method_a' if arm == 'method_a' else 'kl']['guards'].values()):
                cls = 'NOT CREDITABLE'
            rows.append(row('preservation_rec', 8, r.architecture, r.base_mean, r.arm_mean, cls, 'validation',
                            'e3', compared_with={'owt_only': 'OWT-only fine-tune', 'method_a': 'Method A'}[ref]))
        cells = [k for k in crit if re.fullmatch(r'layer\d+_\w+', k)]
        part = 'method_a' if arm == 'method_a' else 'kl'
        verdicts = [{'layer': int(k[5:].split('_')[0]), 'architecture': k.split('_')[1],
                     'truth': crit[k][part]['class_truth'],
                     'behaviour': crit[k][part].get('class_behaviour'), 'ev': 'validation', 'src': S['impl_crit']}
                    for k in cells]
        summary = ('Moves only one frozen reader (the MLP truth probe). Logistic and re-fitted readers, behaviour and the causal '
                   'share do not change.' if arm == 'method_a' else
                   'Lowers behavioural damage, but the truth gap gets worse in some cells, and two layer-8 SAEs break the '
                   'sparsity guard.')
        out.append({'id': 'method_a' if arm == 'method_a' else 'output_kl', 'name': name, 'layers': [3, 8],
                    'summary_key': summary,
                    'pre_registered_verdicts': verdicts,
                    'rule': 'A cell improves only if it is better on all 3 seeds and the mean paired difference '
                            'exceeds 2 sd; NOT CREDITABLE means a pre-registered guard (L0 within 5 %, OWT EV, '
                            'ΔCE, cities preference) failed. Verdicts cover layers 3, 8 and 9.',
                    'what': what, 'rows': rows,
                    'serves': {'before': 'owt_only' if arm == 'method_a' else 'method_a',
                               'after': 'method_a' if arm == 'method_a' else 'output_kl'},
                    'excluded': [f'L8/{a}' for a in ARCHS
                                 if not all(crit[f'layer8_{a}']['kl']['guards'].values())] if arm == 'kl' else []})
    return out


# --------------------------------------------------------------------------------------------- Gemma
def gemma():
    m6, hg1, r3, m4g = read('g_m6'), read('g_hg1'), read('g_r3'), read('g_m4')
    manuscript = []
    for r in m6.itertuples():
        h = hg1[hg1.layer == r.layer].iloc[0]
        manuscript.append({
            'layer': int(r.layer), 'release_l0': val(r.release_average_l0, 'validation', 'g_m6'),
            'l0': val(r.l0, 'validation', 'g_m6'), 'ev': val(r.explained_variance, 'validation', 'g_m6'),
            'delta_ce_sae': val(r.delta_ce_sae, 'validation', 'g_m6'),
            'delta_ce_random': val(r.delta_ce_random, 'validation', 'g_m6'),
            'kl': val(r.kl_sae, 'validation', 'g_m6'), 'top1': val(r.top1_agreement_sae, 'validation', 'g_m6'),
            'paired_d': val(h.mean_d, 'validation', 'g_hg1', ci95=[round(h.ci95_lo, 4), round(h.ci95_hi, 4)],
                            verdict=h.verdict_bonferroni)})
    ratio = r3.delta_ce_sae / r3.delta_ce_random
    ladder = {'n_saes': int(len(r3)), 'n_sae_worse_than_random': int((r3.delta_ce_sae > r3.delta_ce_random).sum()),
              'ratio_min': round(float(ratio.min()), 2), 'ratio_max': round(float(ratio.max()), 2),
              'ev': 'validation', 'src': S['g_r3']}
    x = m4g[(m4g.template_set == 'T2_T4') & (m4g.kind == 'persona')].sort_values('layer')
    post = [{'layer': int(r.layer), 'site': 'persona slot' if r.group == 'slot' else 'final token',
             'causal_share': val(r.T_rec_mean / r.T_full_mean, 'validation', 'g_m4', n_pairs=int(r.n_pairs))}
            for r in x.itertuples()]
    USED.add(S['registry'])
    reg = (REPO / S['registry']).read_text().splitlines()

    def reg_line(prefix):
        line = next(ln for ln in reg if ln.startswith(prefix))
        cells = [c.strip() for c in line.strip('|').split('|')]
        # contributor names are dropped from the display text; the registry row keeps them
        return {'result': re.sub(r'\s*\([A-Z][a-z]+ [A-Z][a-z]+\)', '', re.sub(r'\*', '', cells[0])), 'status': re.sub(r'\*', '', cells[1]), 'src': cells[2].strip('`'),
                'registry': S['registry']}
    return {
        'model': 'Gemma-2-2B with public Gemma Scope SAEs (width 16k), residual stream, 512 Pile documents',
        'manuscript': {'per_layer': manuscript, 'ladder': ladder},
        'post_manuscript': {
            'label': 'Registered in docs/results_registry.md after the manuscript was finalised',
            'm4g_causal': post,
            'registry_rows': [reg_line('| M4-G Gemma SAE patch decomposition'), reg_line('| XC-2 Gemma GoT causal'),
                              reg_line('| XC-3 steering parity, GPT-2 vs Gemma'),
                              reg_line('| C4 GPT-2 GoT causal truth-direction test')]},
    }


def main():
    doc = {'generated_from_git_revision': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True,
                                                         text=True).stdout.strip(),
           'manuscript': 'research_paper/Latex/', 'layers': layer_matrix(), 'within_layer': within_layer(),
           'reference_distribution': reference_distribution(), 'methods': methods(), 'gemma': gemma()}
    doc['sources'] = {p: sha256(p) for p in sorted(USED)}
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + '\n')
    print(f'wrote {OUT.relative_to(REPO)} ({OUT.stat().st_size // 1024} KB) from {len(USED)} sources')


if __name__ == '__main__':
    sys.exit(main())
