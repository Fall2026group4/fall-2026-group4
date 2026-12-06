#!/usr/bin/env python3
"""Build the Splice Lab research-explanation PDF (plan §11).

Every number in the PDF comes from the generated files. main.tex itself contains no hand-typed result numbers;
check_pdf_numbers.py enforces this. The generated files are:
* generated/values.tex: one \\V{key} value per number, read from splice_lab/data/research.json, which
  export_research.py reads from committed result files, and from verification_report.json and demo_gpt2.json
  (scripts/build_demo_data.py: verified backend plus an independent recomputation);
* generated/tab_*.tex: tables;
* generated/fig_*.pdf: figures.

Run from the repository root:  python splice_lab/pdf/build_pdf.py   (then latexmk; see splice_lab/README.md)
"""
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams.update({'svg.hashsalt': 'splice-lab', 'font.size': 8.5, 'axes.spines.top': False,
                            'axes.spines.right': False, 'pdf.fonttype': 42})
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PDF = REPO / 'splice_lab/pdf'
GEN = PDF / 'generated'
DATA = REPO / 'splice_lab/data'
LAYERS = ('1', '3', '8', '11')
ARCHS = ('relu', 'topk', 'jumprelu')
AN = {'relu': 'ReLU', 'topk': 'TopK', 'jumprelu': 'JumpReLU', 'batchtopk': 'BatchTopK'}
COL = {'relu': '#1b6ca8', 'topk': '#d1495b', 'jumprelu': '#2e933c'}
EV = {'confirmed test': '\\evc', 'test': '\\evt', 'validation': '\\evv', 'descriptive': '\\evd'}
OUT = {'improved': 'improved', 'no_clear_change': 'no clear change', 'regressed': '\\textbf{worse}',
       'not_creditable': '\\emph{not creditable}'}
VALUES = {}


def f(x, d=3):
    return f'{x:.{d}f}'


def put(key, text):
    assert key not in VALUES, key
    VALUES[key] = str(text)
    return VALUES[key]


def tex_escape(s):
    return (s.replace('\\', '\\textbackslash{}').replace('_', '\\_').replace('%', '\\%').replace('&', '\\&')
            .replace('#', '\\#').replace('Δ', '$\\Delta$').replace('→', '$\\rightarrow$').replace('−', '--')
            .replace('–', '--').replace('‖', '$\\|$').replace('≤', '$\\le$').replace('×', '$\\times$'))


def values(R, rep, ex):
    L = R['layers']
    for l in LAYERS:
        put(f'gotauroc-L{l}', f(L[l]['got_original_auroc']['v'], 2))
        for a in ARCHS:
            c = L[l]['arch'][a]
            for k, d in (('ev', 3), ('nmse', 3), ('delta_ce', 3), ('kl', 3), ('top1', 3), ('delta_ce_random', 3),
                         ('damage_ratio', 2), ('got_refit_gap', 3), ('got_frozen_gap', 3), ('got_frozen_gap_noise', 3),
                         ('persona_refit_gap', 3), ('causal_share', 3), ('l0', 1)):
                if k in c:
                    put(f'{k}-L{l}-{a}', f(c[k]['v'], d))
                    if c[k].get('sd') is not None:
                        put(f'{k}sd-L{l}-{a}', f(c[k]['sd'], d))
            if 'damage_ratio' in c:
                put(f'damage_ratiomin-L{l}-{a}', f(c['damage_ratio']['min'], 2))
    ratios = [L[l]['arch'][a]['damage_ratio']['v'] for l in LAYERS for a in ARCHS]
    put('ratio-min', f(min(ratios), 2))
    put('ratio-max', f(max(ratios), 2))
    refit = [L[l]['arch'][a]['got_refit_gap']['v'] for l in ('8', '11') for a in ARCHS]
    put('refit-min', f(min(refit), 3))
    put('refit-max', f(max(refit), 3))
    for r in R['within_layer']:
        put(f"m0-{r['predictor']}-{r['outcome']}-beta".replace('_', ''), f(r['beta'], 3))
        put(f"m0-{r['predictor']}-{r['outcome']}-p".replace('_', ''), f(r['p_holm'], 4))
    for m in R['methods']:
        for r in m['rows']:
            key = f"{m['id']}-{r['metric']}-L{r['layer']}-{r['architecture']}".replace(' ', '').replace('_', '')
            key = key.replace('Δ', 'd').replace('/', '')
            put(key + '-before', f(r['before'], 4))
            put(key + '-after', f(r['after'], 4))
            if r.get('pct') is not None:
                put(key + '-pct', f(r['pct'], 0))
        if m.get('pre_registered_verdicts'):
            v = m['pre_registered_verdicts']
            put(f"{m['id']}-ncells".replace('_', ''), len(v))
            put(f"{m['id']}-truthimproved".replace('_', ''), sum(x['truth'].startswith('PRELIMINARY') for x in v))
            put(f"{m['id']}-truthregressed".replace('_', ''), sum(x['truth'].startswith('REGRESSION') for x in v))
            put(f"{m['id']}-notcreditable".replace('_', ''), sum(x['truth'].startswith('NOT CREDITABLE') for x in v))
    g = R['gemma']
    for r in g['manuscript']['per_layer']:
        put(f"g-dce-L{r['layer']}", f(r['delta_ce_sae']['v'], 3))
        put(f"g-dcer-L{r['layer']}", f(r['delta_ce_random']['v'], 3))
    lad = g['manuscript']['ladder']
    put('g-nsae', lad['n_saes'])
    put('g-nworse', lad['n_sae_worse_than_random'])
    put('g-ratiomin', f(lad['ratio_min'], 2))
    put('g-ratiomax', f(lad['ratio_max'], 2))
    for c in g['post_manuscript']['m4g_causal']:
        put(f"g-causal-L{c['layer']}", f(c['causal_share']['v'], 2))
    # verification and recording
    gates = {x['id']: x for x in rep['gates']}
    put('ver-ngates', len(gates))
    put('ver-npassed', sum(x['passed'] for x in gates.values()))
    put('ver-ncheckpoints', gates['G3']['details']['n_checkpoints'])
    put('ver-g9-n', gates['G9']['details']['n'])
    put('ver-g12-n', gates['G12']['details']['n'])
    put('ver-g9-dce', f"{gates['G9']['details']['max_absdiff_delta_ce']:.1e}")
    put('ver-g12-dce', f"{gates['G12']['details']['max_absdiff_delta_ce']:.1e}")
    put('ver-g9-kl', f"{max(gates['G9']['details']['max_absdiff_kl'], gates['G12']['details']['max_absdiff_kl']):.1e}")
    put('ver-tol', f"{rep['tolerances']['nats']:.0e}".replace('e-0', 'e-'))
    put('ver-p95', f"{gates['G14']['details']['latency_ms_p95']:.0f}")
    put('ver-p50', f"{gates['G14']['details']['latency_ms_p50']:.0f}")
    put('ver-date', rep['generated_utc'][:10])
    put('ver-hash', rep['code_hash'][:12])
    n_same = sum(e['same_top_token'] for e in ex['examples'])
    put('ex-n', len(ex['examples']))
    put('ex-same', n_same)
    put('ex-changed', len(ex['examples']) - n_same)
    put('ex-layer', ex['sae']['layer'])
    put('ex-width', f"{ex['sae']['width']:,}")
    put('ex-k', ex['sae']['k'])
    put('ex-seed', ex['sae']['seed'])
    put('ex-dp', f"{ex['check']['max_abs_prob_diff']:.0e}".replace('e-0', 'e-'))
    put('ex-top1', f"{100 * ex['reference']['top1_agreement']:.1f}")
    put('ex-npred', f"{ex['reference']['n_predictions']:,}")
    put('rev', R['generated_from_git_revision'][:8])
    put('ref-ndocs', R['reference_distribution']['by_sae']['L8/base/topk']['n_docs'])
    for q in ('p10', 'p50', 'p90'):
        put(f'ref-L8topk-kl-{q}', f(R['reference_distribution']['by_sae']['L8/base/topk']['sae']['kl'][q], 3))
        put(f'ref-L8topk-klr-{q}', f(R['reference_distribution']['by_sae']['L8/base/topk']['random']['kl'][q], 3))
    lines = ['% generated by splice_lab/pdf/build_pdf.py; do not edit']
    lines += [f'\\expandafter\\def\\csname v@{k}\\endcsname{{{v}}}' for k, v in sorted(VALUES.items())]
    (GEN / 'values.tex').write_text('\n'.join(lines) + '\n')


def tables(R):
    L = R['layers']
    rows = []
    spec = [('Reconstruction', 'EV $\\uparrow$', 'ev', '\\evt'), ('', 'L0', 'l0', '\\evt'),
            ('Behaviour', '$\\Delta$CE (nats) $\\downarrow$', 'delta_ce', '\\evv'),
            ('', 'KL $\\downarrow$', 'kl', '\\evv'), ('', 'top-1 agreement $\\uparrow$', 'top1', '\\evv'),
            ('', '$\\rho=\\Delta$CE$_{\\text{SAE}}/\\Delta$CE$_{\\text{rand}}$', 'damage_ratio', '\\evv'),
            ('Information', 'GoT re-fitted gap $\\downarrow$', 'got_refit_gap', '\\evv'),
            ('', 'GoT frozen gap (noise)', 'got_frozen_gap', '\\evv'),
            ('', 'persona re-fitted gap $\\downarrow$', 'persona_refit_gap', '\\evv'),
            ('Causal', '$T_{\\text{rec}}/T_{\\text{full}}$ $\\uparrow$', 'causal_share', '\\evv')]
    for prop, lab, k, ev in spec:
        cells = []
        for l in LAYERS:
            vs = []
            for a in ARCHS:
                c = L[l]['arch'][a].get(k)
                if c is None:
                    vs.append(None)
                    continue
                d = 1 if k == 'l0' else 2 if k == 'damage_ratio' else 3
                s = f(c['v'], d)
                if k == 'got_frozen_gap':
                    s += f" ({f(L[l]['arch'][a]['got_frozen_gap_noise']['v'], 2)})"
                if k in ('got_refit_gap', 'got_frozen_gap') and not L[l]['got_informative']:
                    s = f'\\textit{{{s}}}'
                vs.append(s)
            cells.append('n.m.' if all(v is None for v in vs) else ' / '.join(v or 'n.m.' for v in vs))
        rows.append(f'{prop} & {lab} {ev} & ' + ' & '.join(cells) + ' \\\\')
    body = '\n'.join(rows)
    (GEN / 'tab_layers.tex').write_text(
        '\\begin{tabular}{@{}llllll@{}}\\toprule\n'
        'Property & Metric & L1 & L3 & L8 & L11 \\\\ \\midrule\n' + body + '\n\\bottomrule\\end{tabular}\n')

    out = []
    for m in R['methods']:
        out.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textbf{{{tex_escape(m['name'])}}}}} \\\\")
        for r in m['rows']:
            note = ' $^\\dagger$' if r.get('note') else ''
            out.append(f"\\quad {tex_escape(r['metric'])}{note} & L{r['layer']} {AN[r['architecture']]} & "
                       f"{f(r['before'], 4)} & {f(r['after'], 4)} & {OUT[r['outcome']]} & {EV[r['ev']]} \\\\")
        out.append('\\midrule')
    out = out[:-1]
    (GEN / 'tab_methods.tex').write_text(
        '\\begin{longtable}{@{}p{0.36\\linewidth}lrrll@{}}\\toprule\n'
        'Comparison & Cell & Before & After & Outcome & Label \\\\ \\midrule\\endhead\n' + '\n'.join(out) +
        '\n\\bottomrule\\end{longtable}\n')

    g = R['gemma']['manuscript']['per_layer']
    rows = [f"L{r['layer']} & {f(r['l0']['v'], 1)} & {f(r['ev']['v'])} & {f(r['delta_ce_sae']['v'])} & "
            f"{f(r['delta_ce_random']['v'])} & {f(r['kl']['v'])} & {f(r['top1']['v'])} & "
            f"{f(r['paired_d']['v'])} [{f(r['paired_d']['ci95'][0])}, {f(r['paired_d']['ci95'][1])}] \\\\" for r in g]
    (GEN / 'tab_gemma.tex').write_text(
        '\\begin{tabular}{@{}lrrrrrrl@{}}\\toprule\n'
        'Layer & L0 & EV & $\\Delta$CE$_{\\text{SAE}}$ & $\\Delta$CE$_{\\text{rand}}$ & KL & top-1 & SAE$-$random [95\\% CI] '
        '\\\\ \\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\n')

    src = [f"\\url{{{p}}} & \\texttt{{{h[:12]}}} \\\\" for p, h in sorted(R['sources'].items())]
    (GEN / 'tab_sources.tex').write_text(
        '\\begin{longtable}{@{}p{0.78\\linewidth}l@{}}\\toprule\nSource file & SHA-256 (prefix) \\\\ \\midrule\\endhead\n'
        + '\n'.join(src) + '\n\\bottomrule\\end{longtable}\n')


def figures(R):
    L = R['layers']
    x = [int(l) for l in LAYERS]
    panels = [('ev', 'Reconstruction: EV (test) ↑'), ('delta_ce', 'Behaviour: spliced ΔCE, nats ↓'),
              ('got_refit_gap', 'Information: GoT re-fitted gap ↓'), ('causal_share', 'Causal: T_rec/T_full ↑')]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.9))
    for ax, (k, t) in zip(axs, panels):
        for a in ARCHS:
            pts = [(int(l), L[l]['arch'][a][k]) for l in LAYERS if k in L[l]['arch'][a]]
            ax.errorbar([p[0] for p in pts], [p[1]['v'] for p in pts], yerr=[p[1]['sd'] or 0 for p in pts],
                        marker='o', ms=3, lw=1.2, capsize=2, color=COL[a], label=AN[a])
            if k == 'delta_ce':
                ax.plot(x, [L[l]['arch'][a]['delta_ce_random']['v'] for l in LAYERS], ls=':', lw=1, color=COL[a])
        ax.set_title(t, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f'L{v}' for v in x])
    axs[1].text(0.03, 0.93, 'dotted: random error\nof equal norm', transform=axs[1].transAxes, fontsize=6.5, va='top')
    axs[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(GEN / 'fig_layers.pdf')
    plt.close(fig)

    rows = [r for m in R['methods'] if m['id'] in ('scaled', 'kl_finetune') for r in m['rows']
            if r.get('pct') is not None]
    fig, ax = plt.subplots(figsize=(7.2, 2.0))
    labels, vals, cols = [], [], []
    for r in rows:
        m = 'R2' if r in next(m for m in R['methods'] if m['id'] == 'scaled')['rows'] else 'R4'
        labels.append(f"{m} L{r['layer']} {r['metric'].replace('GoT re-fitted truth gap', 'GoT re-fit gap')}")
        vals.append(r['pct'])
        cols.append({'improved': '#2e933c', 'no_clear_change': '#999999', 'regressed': '#d1495b'}[r['outcome']])
    ax.barh(range(len(vals)), vals, color=cols)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.invert_yaxis()
    ax.axvline(0, color='k', lw=0.6)
    ax.set_xlabel('improvement on held-out test (%), positive = better; grey = no clear change, red = worse', fontsize=7)
    fig.tight_layout()
    fig.savefig(GEN / 'fig_methods.pdf')
    plt.close(fig)


def examples_table(ex):
    """tab_examples.tex: every next-token example, top token and probability without and with the SAE."""
    def esc(t):
        t = t.replace('\\', '\x00')                      # placeholder so the inserted braces are not escaped
        for a, r in (('&', '\\&'), ('%', '\\%'), ('$', '\\$'), ('#', '\\#'), ('_', '\\_'), ('{', '\\{'), ('}', '\\}'),
                     ('~', '\\textasciitilde{}'), ('^', '\\textasciicircum{}')):
            t = t.replace(a, r)
        t = t.replace('\x00', '\\textbackslash{}')
        return t.replace('\n', '(newline)').strip() or '(space)'
    rows = [r'\begin{tabular}{@{}p{0.47\linewidth}llll@{}}', r'\toprule',
            r'Prompt & \multicolumn{2}{l}{Without SAE} & \multicolumn{2}{l}{With SAE}\\', r'\midrule']
    for e in ex['examples']:
        o, s = e['without_sae'][0], e['with_sae'][0]
        mark = '' if e['same_top_token'] else r' $\ast$'
        rows.append(f"{esc(e['prompt'])}{mark} & \\texttt{{{esc(o['token'])}}} & {100 * o['p']:.1f}\\% & "
                    f"\\texttt{{{esc(s['token'])}}} & {100 * s['p']:.1f}\\%\\\\")
    rows += [r'\bottomrule', r'\end{tabular}']
    (GEN / 'tab_examples.tex').write_text('\n'.join(rows) + '\n')


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    R = json.loads((DATA / 'research.json').read_text())
    rep = json.loads((DATA / 'verification_report.json').read_text())
    ex = json.loads((DATA / 'demo_gpt2.json').read_text())
    assert rep['all_critical_passed'] and ex['check']['max_abs_prob_diff'] <= ex['check']['tolerance_prob']
    values(R, rep, ex)
    tables(R)
    examples_table(ex)
    figures(R)
    subprocess.run(['latexmk', '-pdf', '-interaction=nonstopmode', '-quiet', 'main.tex'], cwd=PDF, check=True)
    print(f'built {PDF / "main.pdf"} with {len(VALUES)} generated values')


if __name__ == '__main__':
    main()
