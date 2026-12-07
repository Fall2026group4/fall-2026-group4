#!/usr/bin/env python3
"""Regenerate every manuscript figure from committed files (no model, no GPU, no new experiment).

Recreated on 2026-11-28 after the original script of this name was lost with the 45-page manuscript source (see
research_paper/RECOVERY_LEDGER.md). It draws the four figures that had no surviving code and re-runs the existing
figure code for the others, all into one new output folder:

  Fig. 1   fig_framework                 architecture/diagrams/build_sae_architecture.py element list (light theme,
                                         without the poster title and footer)
  Fig. 2   fig_methods                   schematic; the only numbers (k ranges, d) are from Sections 3-4
  Fig. 6   fig_crossmodel                results/cross_model/xb_matched_splicing/{analysis_v1,a4_ctx128/analysis_a4}/
                                         summary_by_sae.csv, results/cross_model/xtg_truth_preservation/analysis_v1/
                                         cells_rules.csv
  Fig. 8   fig_scaling                   results/shared/m5_confirmatory_test/m5_rows.csv
  Figs. 3, 5, 7, E.9, F.10, F.11         scripts/shared/build_paper_artifacts.py figure functions (unchanged)
  Figs. 4, H.12                          scripts/gemma/04_pile_gemma_scope_figures.py plotting code, saved as PDF

The manuscript includes the recovered originals from research_paper/Latex_Fig/ and
results/gemma2_pile/gemma_scope_splicing/figures_vector/; this script never writes there. Run from the repository root:
    python scripts/shared/build_final_paper_figures.py [--out-dir research_paper/figures_regenerated]
The output folder must not exist yet (the script refuses to overwrite).

--publication (added 2026-12-05 for the Neural Networks submission; use with --set journal): the same figures and data,
saved with embedded TrueType (Type 42) fonts instead of Type 3, and with the Fig. 7 heatmap and every colour bar drawn as
vector artwork (pcolormesh on the same cell coordinates as imshow; colour-bar solids not rasterised). Without the option
the output is unchanged, so the existing research_paper/Latex_Fig_journal set stays reproducible.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.figure  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
XB = REPO / 'results/cross_model/xb_matched_splicing'
XTG = REPO / 'results/cross_model/xtg_truth_preservation/analysis_v1/cells_rules.csv'
M5 = REPO / 'results/shared/m5_confirmatory_test/m5_rows.csv'
ARCH = REPO / 'architecture/diagrams/build_sae_architecture.py'
GEMMA = REPO / 'scripts/gemma/04_pile_gemma_scope_figures.py'
ARTIFACTS = REPO / 'scripts/shared/build_paper_artifacts.py'

# Okabe-Ito colours (colour-blind safe)
BLUE, ORANGE, GREEN, YELLOW, PINK, SKY, GREY = '#0072B2', '#D55E00', '#009E73', '#E69F00', '#CC79A7', '#56B4E9', '#777777'
SAVE_KW = dict(bbox_inches='tight', metadata={'CreationDate': None, 'ModDate': None})


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save(fig, out, name):
    fig.savefig(out / f'{name}.pdf', **SAVE_KW)
    fig.savefig(out / f'{name}.svg', bbox_inches='tight', metadata={'Date': None})
    plt.close(fig)
    print(out / f'{name}.pdf')


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=.25, lw=.5)


# ----------------------------------------------------------------------------------------------- Fig. 1
def fig_framework(out):
    """The committed architecture diagram, black on white, without its poster title (y < 80) and footer (y > 985)."""
    arch = load_module(ARCH, 'sae_architecture')       # builds the element list; its own renderer is not called
    fg, bg = '#000000', '#FFFFFF'
    y0, y1 = 89, 979
    plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix'})
    fig = plt.figure(figsize=(arch.W / 100, (y1 - y0) / 100), facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, arch.W)
    ax.set_ylim(y1, y0)
    ax.axis('off')
    for e in arch.E:
        if e['k'] == 'text' and not (y0 < e['y'] < y1):
            continue
        if e['k'] == 'rect':
            fill = fg if e['fill'] == arch.FG else bg
            ax.add_patch(Rectangle((e['x'], e['y']), e['w'], e['h'], fc=fill, ec=fg, lw=e['lw']))
            n = len(e['lines'])
            if n:
                sizes = [s for _, s, _ in e['lines']]
                gaps = [max(a, b) * 1.75 for a, b in zip(sizes, sizes[1:])]
                y = e['y'] + e['h'] / 2 - sum(gaps) / 2
                for i, (s, sz, b) in enumerate(e['lines']):
                    ax.text(e['x'] + e['w'] / 2, y, s, color=fg, fontsize=sz, ha='center', va='center',
                            fontweight='bold' if b else 'normal')
                    if i < n - 1:
                        y += gaps[i]
        elif e['k'] == 'poly':
            ax.add_patch(Polygon(e['pts'], closed=True, fc=bg, ec=fg, lw=e['lw']))
            cx = sum(p[0] for p in e['pts']) / 4
            cy = sum(p[1] for p in e['pts']) / 4
            for i, (s, sz, b) in enumerate(e['label']):
                ax.text(cx, cy - 12 + i * 26, s, color=fg, fontsize=sz, ha='center', va='center',
                        fontweight='bold' if b else 'normal')
        elif e['k'] == 'text':
            ax.text(e['x'], e['y'], e['s'], color=fg, fontsize=e['size'], ha=e['ha'], va='center',
                    fontweight='bold' if e['bold'] else 'normal')
        elif e['k'] == 'arrow':
            pts = e['pts']
            for a, b in zip(pts[:-2], pts[1:-1]):
                ax.plot([a[0], b[0]], [a[1], b[1]], color=fg, lw=e['lw'], solid_capstyle='butt')
            ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>' if e['head'] else '-', mutation_scale=14,
                                         color=fg, lw=e['lw'], shrinkA=0, shrinkB=0))
    fig.savefig(out / 'fig_framework.pdf', facecolor=bg, metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(out / 'fig_framework.svg', facecolor=bg, metadata={'Date': None})
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)
    print(out / 'fig_framework.pdf')


def fig_framework_journal(out):
    """Paper-only simplified Fig. 1 (journal set): pipeline, SAE with its three defining equations, and one metric per
    property, drawn at text width so that no type is below 7 pt. Notation follows Eqs. (1)-(10) of the manuscript."""
    fg = '#000000'
    plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix'})
    W, H = 1000, 560
    fig = plt.figure(figsize=(6.5, 6.5 * H / W), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis('off')

    def box(x, y, w, h, lines, lw=1.0):
        ax.add_patch(Rectangle((x, y), w, h, fc='white', ec=fg, lw=lw))
        n = len(lines)
        for i, (t, sz, b) in enumerate(lines):
            ax.text(x + w / 2, y + h / 2 + (i - (n - 1) / 2) * 17, t, fontsize=sz, ha='center', va='center',
                    fontweight='bold' if b else 'normal')

    def arr(pts, lw=1.0):
        for a, b in zip(pts[:-2], pts[1:-1]):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=fg, lw=lw)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=9, color=fg, lw=lw,
                                     shrinkA=0, shrinkB=0))

    def txt(x, y, t, sz=8, bold=False, ha='center'):
        ax.text(x, y, t, fontsize=sz, ha=ha, va='center', fontweight='bold' if bold else 'normal')

    CY = 205
    box(8, CY - 40, 92, 80, [('Input', 8.5, True), ('tokens', 8.5, True), (r'$t_1,\ldots,t_T$', 8.5, False)])
    arr([(100, CY), (118, CY)])
    box(118, CY - 55, 118, 110, [('Frozen LLM', 8.5, True), ('GPT-2 Small or', 7.5, False), ('Gemma-2-2B', 7.5, False),
                                 (r'layers $1,\ldots,\ell-1$', 7.5, False)])
    arr([(236, CY), (254, CY)])
    box(254, CY - 32, 76, 64, [(r'$\mathbf{x}\in\mathbb{R}^{d}$', 9.5, False), ('activation', 7, False)])
    arr([(330, CY), (350, CY)])
    # original pathway
    ax.plot([292, 292], [CY - 32, 38], color=fg, lw=1.0)
    arr([(292, 38), (812, 38)])
    txt(552, 26, r'original pathway: $\mathbf{x}$ continues unchanged', 8)
    box(812, 8, 180, 62, [('Frozen LLM', 8.5, True), (r'layers $\ell,\ldots,L$; output $p$', 7.5, False)])
    # SAE
    ax.add_patch(Rectangle((350, 80), 366, 262, fc='white', ec=fg, lw=1.8))
    txt(533, 98, 'Sparse autoencoder', 9.5, True)
    ax.add_patch(Polygon([(368, 165), (448, 140), (448, 270), (368, 245)], closed=True, fc='white', ec=fg, lw=1.0))
    txt(408, 196, 'Encoder', 8.5, True)
    txt(408, 216, r'$d\rightarrow m$', 8)
    arr([(448, CY), (520, CY)])
    for i in range(10):
        ax.add_patch(Rectangle((520, 140 + i * 13), 20, 13, fc=fg if i in (1, 5, 7) else 'white', ec=fg, lw=.6))
    arr([(540, CY), (618, CY)])
    ax.add_patch(Polygon([(618, 140), (698, 165), (698, 245), (618, 270)], closed=True, fc='white', ec=fg, lw=1.0))
    txt(658, 196, 'Decoder', 8.5, True)
    txt(658, 216, r'$m\rightarrow d$', 8)
    txt(533, 292, r'$\mathbf{z}=f\!\left(W_{\mathrm{enc}}(\mathbf{x}-\mathbf{b}_{\mathrm{dec}})+\mathbf{b}_{\mathrm{enc}}\right)$,'
                  r'$\quad\hat{\mathbf{x}}=W_{\mathrm{dec}}\mathbf{z}+\mathbf{b}_{\mathrm{dec}}$', 8.5)
    txt(533, 318, r'$f$: ReLU, TopK or JumpReLU;  $\Vert\mathbf{z}\Vert_0\ll m$', 8)
    arr([(716, CY), (734, CY)])
    box(734, CY - 32, 64, 64, [(r'$\hat{\mathbf{x}}\in\mathbb{R}^{d}$', 9.5, False), ('reconstr.', 7, False)])
    arr([(798, CY), (812, CY)])
    box(812, CY - 55, 180, 110, [('Frozen LLM', 8.5, True), (r'layers $\ell,\ldots,L$', 7.5, False),
                                 ('(same weights)', 7, False), (r'output $\hat{p}$', 7.5, False)])
    txt(902, 282, r'splice $\mathbf{x}\leftarrow\hat{\mathbf{x}}$ at layer $\ell$', 8)
    # four properties
    txt(500, 372, r'Faithfulness: original ($\mathbf{x}$, $p$) versus reconstructed ($\hat{\mathbf{x}}$, $\hat{p}$)', 9.5, True)
    props = [('1  Reconstruction', r'$\mathrm{EV}=1-\frac{\sum\Vert\mathbf{x}-\hat{\mathbf{x}}\Vert^2}'
                                   r'{\sum\Vert\mathbf{x}-\bar{\mathbf{x}}\Vert^2}$', r'at matched $L_0$'),
             ('2  Information', r'$\Delta\mathrm{AUROC}$ of frozen', r'and re-fitted readers'),
             ('3  Behaviour', r'$\Delta\mathrm{CE}=\mathrm{CE}(\hat{p})-\mathrm{CE}(p)$', r'$\mathrm{KL}(p\,\Vert\,\hat{p})$'),
             ('4  Causal', r'$T(\Delta_{\mathrm{rec}})\,/\,T(\Delta)$', 'patched at a located site')]
    for j, (t, a, b) in enumerate(props):
        x0 = 8 + j * 248
        ax.add_patch(Rectangle((x0, 392), 238, 160, fc='white', ec=fg, lw=1.0))
        txt(x0 + 119, 416, t, 9, True)
        txt(x0 + 119, 462, a, 8.5)
        txt(x0 + 119, 500, b, 8.5)
    fig.savefig(out / 'fig_framework.pdf', facecolor='white', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(out / 'fig_framework.svg', facecolor='white', metadata={'Date': None})
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)
    print(out / 'fig_framework.pdf')


_ORIG_SAVEFIG = matplotlib.figure.Figure.savefig
PUBLICATION = False     # set by --publication: Type 42 fonts and vector heatmap / colour bars (see module docstring)


def _journal_savefig(self, fname, *a, **k):
    """Journal set only: one term for one reader ('re-fitted', as in the text) and no embedded results-folder titles or
    footnotes (the caption carries them). Data, axes and marks are untouched."""
    from matplotlib.text import Text
    for t in self.findobj(Text):
        if 're-trained' in t.get_text():
            t.set_text(t.get_text().replace('re-trained', 're-fitted'))
    if 'fig_m2' in str(fname):
        # loc='best' lands on the noise and PCA curves in recent matplotlib; use the recovered figure's position.
        for ax in self.axes:
            if ax.get_legend() is not None:
                ax.get_legend().set_loc('upper left')
    if PUBLICATION:
        from matplotlib.collections import QuadMesh
        for qm in self.findobj(QuadMesh):     # colour-bar solids are rasterised by matplotlib for >= 50 colours
            qm.set_rasterized(False)
            qm.set_edgecolor('face')          # hairline edge in the cell's own colour: no anti-aliasing seams
            qm.set_linewidth(0.3)
        with matplotlib.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
            return _ORIG_SAVEFIG(self, fname, *a, **k)
    return _ORIG_SAVEFIG(self, fname, *a, **k)


# ----------------------------------------------------------------------------------------------- Figs. 4 and H.12
# Journal set only: the two Gemma manuscript figures redrawn for print at the 6.5 in text width (elsarticle 3p), with
# no text below 7 pt. Inputs, input-hash checks, the H-G1 recomputation check, the per-document statistic, the jitter
# seed, the marks and the axis limits are those of scripts/gemma/04_pile_gemma_scope_figures.py (fig2, fig3); only the
# canvas, panel arrangement, font sizes and wording of the panel titles change. The embedded results-folder title and
# footer are left out because the manuscript captions carry them.
GEM_TICK, GEM_LABEL, GEM_TITLE, GEM_NOTE = 7.5, 7.5, 8, 7     # pt at final size (figures are included at \linewidth)


def _gem_style(gem, ax, title, ylabel=None):
    gem.style(ax, title, ylabel)
    ax.set_facecolor('white')
    ax.tick_params(labelsize=GEM_TICK)
    ax.title.set_fontsize(GEM_TITLE)
    ax._left_title.set_fontsize(GEM_TITLE)
    if ylabel:
        ax.yaxis.label.set_fontsize(GEM_LABEL)


def _gem_layer_axis(gem, ax, layers, labels=None):
    gem.layer_axis(ax, layers)
    ax.set_xticklabels(labels or [f'layer {L}' for L in layers], color=gem.INK2, fontsize=GEM_TICK)


def _gem_value_labels(gem, ax, x, v, fmt):
    for xi, vi in zip(x, v):
        ax.annotate(format(vi, fmt), (xi, vi), xytext=(6, 0), textcoords='offset points', fontsize=GEM_NOTE,
                    color=gem.INK2, va='center')


def fig_gemma_splicing_journal(gem, s, layers, out):
    """Fig. H.12: same four quantities, intervals and zero-based axes as gemma fig2, as a 2 x 2 grid."""
    x = np.arange(len(layers))
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0), facecolor='white')
    ax = axes[0, 0]
    _gem_style(gem, ax, '(a) $\\Delta$CE when spliced\n(nats / prediction; lower is better)')
    gem.point_ci(ax, x - 0.12, s.delta_ce_sae, s.delta_ce_sae_ci95_lo, s.delta_ce_sae_ci95_hi, gem.SAE_C,
                 'SAE reconstruction')
    gem.point_ci(ax, x + 0.12, s.delta_ce_random, s.delta_ce_random_ci95_lo, s.delta_ce_random_ci95_hi, gem.RAND_C,
                 'norm-matched random error', marker='s')
    _gem_value_labels(gem, ax, x - 0.12, s.delta_ce_sae, '.3f')
    _gem_value_labels(gem, ax, x + 0.12, s.delta_ce_random, '.3f')
    gem.zero_axis(ax, s.delta_ce_sae_ci95_hi, False)
    ax.legend(fontsize=GEM_NOTE, frameon=False, labelcolor=gem.INK2, loc='upper left')
    for ax, col, title, bounded in (
            (axes[0, 1], 'kl_sae', '(b) KL(original $\\Vert$ SAE-spliced)\n(nats / prediction; lower is better)', False),
            (axes[1, 0], 'top1_agreement_sae', '(c) Top-1 agreement with original\n(SAE splice; higher is better)', True),
            (axes[1, 1], 'loss_recovered', '(d) Loss recovered vs mean ablation\n(SAE splice; higher is better)', True)):
        _gem_style(gem, ax, title)
        gem.point_ci(ax, x, s[col], s[f'{col}_ci95_lo'], s[f'{col}_ci95_hi'], gem.SAE_C)
        _gem_value_labels(gem, ax, x, s[col], '.3f')
        gem.zero_axis(ax, s[f'{col}_ci95_hi'], bounded)
    for ax in axes.flat:
        _gem_layer_axis(gem, ax, layers)
    fig.tight_layout(h_pad=1.5)
    save(fig, out, 'fig2_splicing_by_layer')


def fig_gemma_hg1_journal(gem, d, h, layers, out):
    """Fig. 4: same per-document differences (same jitter seed), boxes, mean d and 95 % / 98.33 % intervals and
    verdicts as gemma fig3, at text width."""
    rng = np.random.default_rng(gem.JITTER_SEED)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.3), facecolor='white', gridspec_kw={'width_ratios': [1.2, 1]})
    _gem_style(gem, a, '(a) Per-document paired difference\n$d=\\Delta\\mathrm{CE}_{\\mathrm{SAE}}-'
                       '\\Delta\\mathrm{CE}_{\\mathrm{random}}$ (box = quartiles)', 'd (nats / prediction)')
    for i, L in enumerate(layers):
        v = d.loc[d.layer == L, 'd'].to_numpy()
        a.scatter(i + rng.uniform(-0.28, 0.28, len(v)), v, s=4, color=gem.SAE_C, alpha=0.35, linewidths=0, zorder=2)
        a.boxplot(v, positions=[i], widths=0.5, showfliers=False, patch_artist=True, zorder=3,
                  boxprops=dict(facecolor='none', edgecolor=gem.INK, lw=1.0), medianprops=dict(color=gem.INK, lw=1.3),
                  whiskerprops=dict(color=gem.INK, lw=0.9), capprops=dict(color=gem.INK, lw=0.9))
    a.axhline(0, color=gem.INK2, lw=0.9, ls='--', zorder=1)
    _gem_layer_axis(gem, a, layers, [f'layer {L}\n{(d.loc[d.layer == L, "d"] > 0).mean():.0%} of docs\nwith d > 0'
                                     for L in layers])

    _gem_style(gem, b, '(b) Mean d: 95 % CI (thick),\nBonferroni 98.33 % CI (thin)', 'mean d (nats / prediction)')
    x = np.arange(len(layers))
    b.errorbar(x, h.mean_d, yerr=[h.mean_d - h['ci98.33_lo'], h['ci98.33_hi'] - h.mean_d], fmt='none',
               ecolor=gem.SAE_C, elinewidth=1, capsize=5, zorder=2)
    b.errorbar(x, h.mean_d, yerr=[h.mean_d - h.ci95_lo, h.ci95_hi - h.mean_d], fmt='none', ecolor=gem.SAE_C,
               elinewidth=3.2, capsize=0, zorder=3)
    b.scatter(x, h.mean_d, s=36, color='white', edgecolors=gem.SAE_C, linewidths=1.5, zorder=4)
    for i, r in enumerate(h.itertuples()):
        b.annotate(f'{r.mean_d:.3f}\n[{r.ci95_lo:.3f}, {r.ci95_hi:.3f}]\n{r.verdict}', (i, r.mean_d),
                   xytext=(9, 0), textcoords='offset points', fontsize=GEM_NOTE, color=gem.INK2, va='center')
    b.axhline(0, color=gem.INK2, lw=0.9, ls='--', zorder=1)
    b.set_ylim(bottom=min(0, float(h['ci98.33_lo'].min())) - 0.01)
    _gem_layer_axis(gem, b, layers)
    b.set_xlim(-0.6, len(layers) - 0.4 + 0.9)          # room for the value labels right of the last layer
    fig.tight_layout(w_pad=1.5)
    save(fig, out, 'fig3_h_g1_paired_difference')


def gemma_journal(out):
    """Load and verify the Gemma inputs exactly as scripts/gemma/04_pile_gemma_scope_figures.py main() does."""
    gem = load_module(GEMMA, 'gemma_figures')
    gem.check_inputs()                                   # run_info, failure files, input SHA-256, validity gates
    prereg = json.loads((gem.EXP / 'preregistration.json').read_text(encoding='utf-8'))
    layers = list(prereg['layers'])
    s = pd.read_csv(gem.EXP / 'summary_by_layer.csv').set_index('layer').loc[layers].reset_index()
    h = pd.read_csv(gem.EXP / 'h_g1.csv').set_index('layer').loc[layers].reset_index()
    d = gem.doc_level_d(pd.read_csv(gem.EXP / 'per_doc_metrics.csv'))
    gem.check_h_g1(d, h)                                 # recomputed mean d must equal h_g1.csv
    gout = out / 'gemma'
    gout.mkdir()
    plt.rcParams.update({'font.family': 'DejaVu Sans'})
    fig_gemma_splicing_journal(gem, s, layers, gout)
    fig_gemma_hg1_journal(gem, d, h, layers, gout)


# ----------------------------------------------------------------------------------------------- Fig. 2
def _box(ax, x, y, w, h, text, fc='white', fs=6.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0', fc=fc, ec='black', lw=.9))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs)


def _arrow(ax, a, b, ls='-', color='black'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=9, color=color, lw=.9, ls=ls,
                                 shrinkA=0, shrinkB=0))


def fig_methods(out, scale=1.0):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0))
    for ax in axes.flat:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7)
        ax.axis('off')
    tint_b, tint_o = '#EEF3F9', '#FBEEE3'
    # (a) frozen versus re-fitted readers
    ax = axes[0, 0]
    ax.set_title('(a) Frozen versus re-fitted readers', fontsize=9, fontweight='bold')
    _box(ax, 0.0, 5.3, 2.2, 1.0, '$x$\noriginal')
    _box(ax, 2.7, 5.3, 2.4, 1.0, 'reader $w$\nfitted on $x$', tint_b)
    ax.text(5.25, 5.8, r'$A_x=\mathrm{AUROC}(w^\top x)$', fontsize=8, va='center')
    _box(ax, 0.0, 3.3, 2.2, 1.0, '$\\hat{x}$\nreconstruction')
    _box(ax, 2.7, 3.3, 2.4, 1.0, 'same $w$, frozen', tint_b)
    ax.text(5.25, 3.8, r'$G_{\mathrm{frz}}=A_x-\mathrm{AUROC}(w^\top\hat{x})$', fontsize=8, va='center')
    _box(ax, 0.0, 1.2, 2.2, 1.0, '$\\hat{x}$ of training\nstatements')
    _box(ax, 2.7, 1.2, 2.4, 1.0, "reader $w'$\nre-fitted on $\\hat{x}$", tint_o)
    ax.text(5.25, 1.7, r"$G_{\mathrm{refit}}=A_x-\mathrm{AUROC}(w'^\top\hat{x})$", fontsize=8, va='center')
    for y in (5.8, 3.8, 1.7):
        _arrow(ax, (2.2, y), (2.7, y))
    _arrow(ax, (3.9, 5.3), (3.9, 4.3), ls='--')
    ax.text(4.0, 0.45, 'frozen: is $\\hat{x}$ where the original reader looks?\nre-fitted: is the label still decodable?',
            ha='center', va='center', fontsize=7, color=GREY)
    # (b) three ways to match a PCA reference
    ax = axes[0, 1]
    ax.set_title('(b) Three ways to match a PCA reference', fontsize=9, fontweight='bold')
    d, x0, x1, y = 768, 0.6, 9.2, 3.9
    sx = lambda k: x0 + (x1 - x0) * k / d  # noqa: E731
    ax.plot([x0, x1], [y, y], color='black', lw=.9)
    for xx in (x0, x1):
        ax.plot([xx, xx], [y - .12, y + .12], color='black', lw=.9)
    ax.text(x0, y - .45, '0', ha='center', fontsize=7)
    ax.text(x1, y - .45, f'$d={d}$', ha='center', fontsize=7)
    ax.add_patch(Rectangle((sx(54), y - .12), sx(128) - sx(54), .24, color=GREEN))
    ax.add_patch(Rectangle((sx(298), y - .12), sx(519) - sx(298), .24, color=ORANGE))
    ax.add_patch(Polygon([(sx(128) - .12, y + .14), (sx(128) + .12, y + .14), (sx(128), y - .14)], color=BLUE))
    ax.text(1.4, 6.0, 'task-level L0\n$k=54$–128', ha='center', fontsize=7, color=GREEN)
    ax.text(5.6, 6.0, 'equal reconstruction error\n$k=298$–519', ha='center', fontsize=7, color=ORANGE)
    ax.text(sx(128), 4.6, 'equal active budget\n$k=128$', ha='center', fontsize=7, color=BLUE)
    ax.text(5.0, 2.4, r'PCA basis $U_k$ fitted on OWT activations:  $\hat{x}_{\mathrm{PCA}}=\bar{x}+U_kU_k^\top(x-\bar{x})$',
            ha='center', fontsize=7.5)
    ax.text(5.0, 1.4, r'compared quantity:  $G^{\mathrm{SAE}}_{\mathrm{refit}}-G^{\mathrm{PCA}}_{\mathrm{refit}}$'
                      '  (lower favours the SAE)', ha='center', fontsize=7.5)
    ax.text(5.0, 0.45, 'each SAE activates about 128 latents per token on OWT', ha='center', fontsize=7, color=GREY)
    # (c) norm-matched random-error control
    ax = axes[1, 0]
    ax.set_title('(c) Norm-matched random-error control', fontsize=9, fontweight='bold')
    ax.text(0.1, 6.3, r'$u$: uniform random unit direction; both perturbations have norm $\Vert e\Vert$', fontsize=7,
            color=GREY)
    o, x, xh = np.array([0.6, 1.2]), np.array([7.2, 2.8]), np.array([5.8, 3.9])
    xr = x + np.array([0.9, 1.0])
    circle = (ax, tuple(x), np.linalg.norm(xh - x))
    _arrow(ax, tuple(o), tuple(x))
    _arrow(ax, tuple(o), tuple(xh), color=BLUE)
    _arrow(ax, tuple(o), tuple(xr), color=YELLOW)
    ax.plot(*zip(x, xh), ls=':', color=BLUE, lw=.9)
    ax.plot(*zip(x, xr), ls=':', color=YELLOW, lw=.9)
    ax.text(*(x + [0.1, -0.35]), '$x$', fontsize=8)
    ax.text(*(xh + [-1.6, 0.2]), r'$\hat{x}=x-e$', fontsize=8, color=BLUE)
    ax.text(*(xr + [-0.2, 0.25]), r'$\tilde{x}=x+\Vert e\Vert\,u$', fontsize=8, color=YELLOW)
    ax.text(0.1, 0.35, r'ratio $\rho=\Delta\mathrm{CE}(\hat{x})\,/\,\Delta\mathrm{CE}(\tilde{x})$;  $\rho>1$: the SAE error is'
                       '\nmore harmful than a random error of the same size', fontsize=7.5)
    # (d) causal patching and its decomposition
    ax = axes[1, 1]
    ax.set_title('(d) Causal patching and its decomposition', fontsize=9, fontweight='bold')
    _box(ax, 0.0, 4.6, 2.7, 1.1, 'honest prompt\n$x_H=\\hat{x}_H+e_H$', tint_b)
    _box(ax, 0.0, 2.9, 2.7, 1.1, 'dishonest prompt\n$x_U=\\hat{x}_U+e_U$', tint_o)
    ax.text(2.95, 5.4, r'$\Delta=x_H-x_U=\Delta_{\mathrm{rec}}+\Delta_{\mathrm{err}}$', fontsize=7.5)
    ax.text(2.95, 4.7, r'$\Delta_{\mathrm{rec}}=\hat{x}_H-\hat{x}_U,\quad\Delta_{\mathrm{err}}=e_H-e_U$', fontsize=7.5)
    _box(ax, 3.9, 2.3, 3.6, 0.9, r'run with $x_U+v$ at $(\ell,\mathrm{pos})$')
    _arrow(ax, (2.7, 3.2), (3.9, 2.8))
    ax.text(0.3, 1.5, r'$T(v)=\mathrm{KL}(p_H\Vert p_U)-\mathrm{KL}(p_H\Vert p_{U+v})$   (restoration, nats)', fontsize=7.5)
    ax.text(0.3, 0.9, r'preservation $=T(\Delta_{\mathrm{rec}})/T(\Delta)$;   interaction '
                      r'$I=T(\Delta)-T(\Delta_{\mathrm{rec}})-T(\Delta_{\mathrm{err}})$', fontsize=7.5)
    ax.text(0.3, 0.25, 'the error term is kept: every patch adds one vector to $x_U$ (not mediation)', fontsize=7,
            color=GREY)
    if scale != 1.0:                    # journal set: larger type, same layout
        from matplotlib.text import Text
        for t in fig.findobj(Text):
            t.set_fontsize(t.get_fontsize() * scale)
    fig.tight_layout()
    cax, centre, r = circle
    bb = cax.get_window_extent()
    ratio = (bb.width / 10) / (bb.height / 7)          # display size of one x unit over one y unit
    cax.add_patch(Ellipse(centre, 2 * r, 2 * r * ratio, fill=False, ls='--', lw=.7, color=GREY))
    save(fig, out, 'fig_methods')


# ----------------------------------------------------------------------------------------------- Fig. 6
def fig_crossmodel(out, grid=False):
    a4 = pd.read_csv(XB / 'a4_ctx128/analysis_a4/summary_by_sae.csv')
    v1 = pd.read_csv(XB / 'analysis_v1/summary_by_sae.csv')
    xtg = pd.read_csv(XTG)
    sel = lambda d, m, fam: d[(d.model == m) & (d.family == fam) & (d.corpus == 'owt_xm') &  # noqa: E731
                              (d.context == 'shared')].sort_values('depth')
    G, P = ('gemma', 'gemmascope_16k_canonical'), ('gpt2', 'resjb')
    if grid:   # journal layout: 2 x 2 at text width, type >= 7 pt
        fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.4))
        axes = axes.flat
        tfs, lfs, kfs = 8.5, 7, 7.5
    else:
        fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.5))
        tfs, lfs, kfs = 7.5, 5.5, 6.5
    # (a) SAE / random dCE at 128 tokens
    ax = axes[0]
    g, p = sel(a4, *G), sel(a4, *P)
    ax.plot(g.depth, g.ratio_sae_random, '-o', ms=2.5, lw=1, color=ORANGE, label='Gemma Scope 16k')
    ax.fill_between(g.depth, g.ratio_sae_random_lo, g.ratio_sae_random_hi, color=ORANGE, alpha=.2, lw=0)
    ax.errorbar(p.depth, p.ratio_sae_random, yerr=[p.ratio_sae_random - p.ratio_sae_random_lo,
                                                   p.ratio_sae_random_hi - p.ratio_sae_random],
                fmt='--s', ms=3, lw=1, elinewidth=.8, capsize=1.5, color=BLUE, label='GPT-2 res-jb')
    ax.axhline(1, ls=':', color=GREY, lw=.8)
    ax.set_ylim(bottom=0)
    ax.set_title('(a) ΔCE: SAE / random, 128 tok.', fontsize=tfs)
    # (b) L0 per token at 128 versus ~1,024 tokens
    ax = axes[1]
    for d, ls, filled, ctx in [(a4, '-', True, '128 tokens'), (v1, '--', False, '~1,024 tokens')]:
        for (m, fam), c, mk, lab in [(P, BLUE, 's', 'GPT-2'), (G, ORANGE, 'o', 'Gemma')]:
            s = sel(d, m, fam)
            ax.plot(s.depth, s.l0, ls=ls, marker=mk, ms=2.5, lw=1, color=c, mfc=c if filled else 'white',
                    label=f'{lab}, {ctx}')
    ax.set_yscale('log')
    ax.set_title('(b) L0 per token vs context', fontsize=tfs)
    # (c) persona re-fit gap / decodable headroom, persona and neutral control
    ax = axes[2]
    for (m, fam), c, mk, name in [(P, BLUE, 's', 'GPT-2 res-jb'), (G, ORANGE, 'o', 'Gemma Scope 16k')]:
        for task, ls, suffix in [('repe_persona', '-', 'persona'), ('repe_neutral', ':', 'neutral control')]:
            s = xtg[(xtg.model == m) & (xtg.family == fam) & (xtg.task == task)].sort_values('depth')
            ax.plot(s.depth, s.refit_logistic_gap / (s.dx_orig_auroc - 0.5), ls=ls, marker=mk, ms=2.5, lw=1,
                    color=c, label=f'{name}, {suffix}')
    ax.set_ylim(bottom=0)
    ax.set_title('(c) persona re-fit gap / headroom', fontsize=tfs)
    # (d) enrichment of the SAE error along the truth direction (GoT cities)
    ax = axes[3]
    for (m, fam), c, mk, name in [(P, BLUE, 's', 'GPT-2 res-jb'), (G, ORANGE, 'o', 'Gemma Scope 16k')]:
        s = xtg[(xtg.model == m) & (xtg.family == fam) & (xtg.task == 'got_cities')].sort_values('depth')
        s = s.dropna(subset=['dx_error_truth_enrichment'])
        ax.errorbar(s.depth, s.dx_error_truth_enrichment,
                    yerr=[s.dx_error_truth_enrichment - s.dx_error_truth_enrichment_ci_low,
                          s.dx_error_truth_enrichment_ci_high - s.dx_error_truth_enrichment],
                    fmt='-' + mk, ms=2.5, lw=1, elinewidth=.8, capsize=1.5, color=c, label=name)
    ax.set_yscale('log')
    ax.axhline(1, ls=':', color=GREY, lw=.8)
    ax.set_title('(d) error enrichment, truth dir.', fontsize=tfs)
    for ax in axes:
        style(ax)
        ax.tick_params(labelsize=kfs)
        ax.set_xlabel('relative depth', fontsize=tfs)
        ax.set_xticks([0, .5, 1])
        ax.legend(frameon=False, fontsize=lfs, loc='upper center', bbox_to_anchor=(.5, -.24 if grid else -.30),
                  ncol=2 if grid else 1)
        ax.xaxis.labelpad = 1
    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    save(fig, out, 'fig_crossmodel')


# ----------------------------------------------------------------------------------------------- Fig. 8
SCALING = [  # (family, name, label, colour, marker, filled)
    ('old', 'relu', 'base ReLU (3,072)', YELLOW, 'o', False),
    ('old', 'topk', 'base TopK (3,072)', BLUE, 's', False),
    ('old', 'jumprelu', 'base JumpReLU (3,072)', GREEN, '^', False),
    ('r2', 'relu', 'scaled ReLU (12,288)', YELLOW, 'o', True),
    ('r2', 'topk', 'scaled TopK (12,288)', BLUE, 's', True),
    ('r2', 'batchtopk', 'scaled BatchTopK (12,288)', PINK, 'D', True),
    ('r2', 'topk_w3072', 'scaled-recipe TopK (3,072)', SKY, 'P', True),
]


def fig_scaling(out, grid=False):
    d = pd.read_csv(M5)
    metrics = [('owt_nmse', '(a) OWT NMSE (↓)'), ('splice_delta_ce', '(b) spliced ΔCE, nats (↓)'),
               ('got_cities__refit_logistic_gap', '(c) truth re-fit gap (↓)'),
               ('splice_sae_vs_noise_delta_ce_ratio', '(d) ΔCE: SAE / random error')]
    layers = [1, 8, 11]
    if grid:
        fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0))
        axes = list(axes.flat)
        tfs, kfs, lfs = 8.5, 7.5, 7.5
    else:
        fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.2))
        tfs, kfs, lfs = 7.5, 6.5, 6.5
    offs = np.linspace(-.32, .32, len(SCALING))
    for ax, (m, title) in zip(axes, metrics):
        for (fam, name, lab, c, mk, filled), off in zip(SCALING, offs):
            for i, L in enumerate(layers):
                v = d[(d.family == fam) & (d.name == name) & (d.layer == L)][m].dropna()
                if v.empty:
                    continue
                ax.scatter(np.full(len(v), i + off), v, s=4, color=c, alpha=.45, lw=0)
                ax.scatter([i + off], [v.mean()], s=22, marker=mk, color=c, facecolors=c if filled else 'none',
                           lw=1, label=lab if i == len(layers) - 1 else None, zorder=3)
        if m == 'got_cities__refit_logistic_gap':
            ax.text(-.4, ax.get_ylim()[1] * .97, 'layers 8, 11 only', fontsize=kfs - 1, color=GREY, va='top')
        if m == 'splice_sae_vs_noise_delta_ce_ratio':
            ax.axhline(1, ls='--', color=GREY, lw=.8)
        ax.set_xticks(range(3), [f'L{L}' for L in layers])
        ax.set_xlim(-.6, 2.6)
        ax.set_ylim(bottom=0)
        ax.set_title(title, fontsize=tfs)
        ax.tick_params(labelsize=kfs)
        style(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3 if grid else 4, frameon=False, fontsize=lfs, loc='upper center', bbox_to_anchor=(.5, .02))
    fig.tight_layout()
    save(fig, out, 'fig_scaling')


# ----------------------------------------------------------------------------------------------- main
# ----------------------------------------------------------------------------------------------- journal Figs. 3, 5, 7
# Journal set only: redrawn at the 6.5 in text width so that no essential text is below 7 pt. Each reads the same
# committed tables through build_paper_artifacts.read() and plots the same columns, colours and marks as the
# corresponding build_paper_artifacts figure function (named in each docstring); only the canvas, type sizes, panel
# labels and legend placement change. Evidence labels (TEST / VALIDATION) are carried by the captions.
J_TICK, J_LABEL, J_TITLE, J_NOTE = 7.5, 7.5, 8, 7


def _j_axes(ax, title):
    ax.set_title(title, loc='left', fontsize=J_TITLE)
    ax.tick_params(labelsize=J_TICK)
    ax.xaxis.label.set_fontsize(J_LABEL)
    ax.yaxis.label.set_fontsize(J_LABEL)


def fig_recon_behaviour_journal(art, out):
    """Fig. 3 (art.fig_recon_behaviour): OWT test EV with seed sd, and spliced dCE, per architecture and layer."""
    rc, sp = art.read('recon'), art.read('splice')
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.7))
    for a in art.ARCHS:
        r = rc[rc.architecture == a].sort_values('layer')
        ax[0].errorbar(r.layer, r.ev_mean, yerr=r.ev_sd, marker='o', ms=2.5, lw=1.1, color=art.COLORS[a],
                       label=art.ANAME[a])
        s = sp[sp.architecture == a].sort_values('layer')
        ax[1].plot(s.layer, s.owt__delta_ce_mean, marker='o', ms=2.5, lw=1.1, color=art.COLORS[a], label=art.ANAME[a])
    ax[0].set(xlabel='GPT-2 layer', ylabel='OWT test explained variance')
    ax[1].set(xlabel='GPT-2 layer', ylabel='Spliced $\\Delta$CE (nats/token)')
    _j_axes(ax[0], '(a) Reconstruction')
    _j_axes(ax[1], '(b) Behaviour')
    for x in ax:
        x.set_xticks(range(12))
        x.grid(alpha=.3)
    ax[0].legend(frameon=False, fontsize=J_NOTE, loc='upper right')
    fig.tight_layout(w_pad=2)
    save(fig, out, 'fig_reconstruction_behaviour')


def fig_m2_journal(art, out):
    """Fig. 5 (art.fig_m2): frozen (dashed) and re-fitted (solid) logistic gaps per architecture, noise and PCA
    references; the legend sits below the panels so that it covers no curve."""
    from matplotlib.lines import Line2D
    d = art.read('m2')
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.15), sharey=True)
    for ax, t, title in ((axes[0], 'got_cities', '(a) GoT truth (geographic)'),
                         (axes[1], 'repe_persona', '(b) RepE-LM persona')):
        s = d[d.task == t]
        for a in art.ARCHS:
            x = s[s.architecture == a].sort_values('layer')
            ax.plot(x.layer, x.frozen_logistic_gap_mean, color=art.COLORS[a], lw=1, ls='--')
            ax.plot(x.layer, x.refit_logistic_gap_mean, color=art.COLORS[a], lw=1.6, label=f'{art.ANAME[a]} re-fitted')
        x = s[s.architecture == 'relu'].sort_values('layer')
        ax.plot(x.layer, x.noise_frozen_logistic_gap_mean, color='grey', lw=1, ls=':', label='noise, frozen (ReLU norm)')
        ax.plot(x.layer, x.pca_refit_logistic_gap, color='black', lw=1.1, label='PCA re-fitted (ReLU-matched)')
        ax.set(xlabel='GPT-2 layer')
        _j_axes(ax, title)
        ax.set_xticks(range(12))
        ax.grid(alpha=.3)
    axes[0].set_ylabel('AUROC gap (original $-$ reconstructed)', fontsize=J_LABEL)
    h, l = axes[1].get_legend_handles_labels()
    h.append(Line2D([], [], color='grey', lw=1, ls='--'))
    l.append('frozen logistic (dashed, same colours)')
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=J_NOTE, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.5)
    save(fig, out, 'fig_m2_information')


def fig_causal_journal(art, out):
    """Fig. 7 (art.fig_m3 and art.fig_m4 in one figure): (a) E_share per layer and position group at resid_pre,
    (b) T_rec/T_full with seed sd at the three selected sites."""
    d = art.read('m3')
    groups = ['slot', 'post_slot_instruction', 'assistant_span', 'prefix_excl_final', 'final']
    glab = ['persona\nslot', 'instruction\nafter slot', '"ASSIS-\nTANT:"', 'statement\nprefix', 'final\ntoken']
    d = d[d.site.str.startswith('blocks.') & d.site.str.endswith('hook_resid_pre')]
    M = np.full((12, len(groups)), np.nan)
    for r in d.itertuples():
        if r.group in groups:
            M[int(r.layer_index), groups.index(r.group)] = r.E_share
    fig = plt.figure(figsize=(6.5, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.045, 0.95], wspace=0.12)
    ax, cax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    if PUBLICATION:   # vector cells at exactly the imshow cell positions (centres at integer row and column indices)
        im = ax.pcolormesh(np.arange(M.shape[1] + 1) - 0.5, np.arange(M.shape[0] + 1) - 0.5, np.ma.masked_invalid(M),
                           cmap='viridis', vmin=0, vmax=1, shading='flat', edgecolors='none', rasterized=False)
        ax.set_xlim(-0.5, M.shape[1] - 0.5)
        ax.set_ylim(-0.5, M.shape[0] - 0.5)
    else:
        im = ax.imshow(M, aspect='auto', cmap='viridis', vmin=0, vmax=1, origin='lower')
    ax.set_xticks(range(len(groups)), glab)
    ax.set_yticks(range(12))
    ax.set_ylabel('GPT-2 layer (resid_pre)')
    for i in range(12):
        for j in range(len(groups)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=J_NOTE,
                        color='white' if M[i, j] < .6 else 'black')
    _j_axes(ax, '(a) Share of the effect restored, $E$')
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=J_TICK)

    m4 = art.read('m4')
    sites = ['blocks.1.hook_resid_pre|slot', 'blocks.8.hook_resid_pre|final', 'blocks.11.hook_resid_pre|final']
    lab = ['L1\npersona\nslot', 'L8\nfinal\ntoken', 'L11\nfinal\ntoken']
    w = 0.25
    for i, a in enumerate(art.ARCHS):
        r = [m4[(m4.site == s) & (m4.architecture == a)].iloc[0] for s in sites]
        bx.bar(np.arange(3) + (i - 1) * w, [x.preservation_rec for x in r], w, yerr=[x.preservation_rec_sd for x in r],
               color=art.COLORS[a], label=art.ANAME[a], capsize=2)
    bx.axhline(1, color='k', lw=.6)
    bx.set_xticks(range(3), lab)
    bx.set(ylabel='$T(\\Delta_{\\mathrm{rec}})\\,/\\,T(\\Delta)$', ylim=(0, 1.22))
    bx.set_yticks(np.arange(0, 1.01, 0.2))
    bx.legend(frameon=False, fontsize=J_NOTE, ncol=3, loc='upper center', handlelength=1.2, columnspacing=1.0)
    bx.grid(axis='y', alpha=.3)
    _j_axes(bx, '(b) Effect carried by the reconstruction')
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.2, top=0.91)
    pos = bx.get_position()
    bx.set_position([pos.x0 + 0.11, pos.y0, pos.width - 0.11, pos.height])   # clear of the colour-bar ticks
    save(fig, out, 'fig_causal')


def fig_methods_journal(out):
    """Fig. 2 redrawn for print: the same four panels and content as fig_methods (the recovered schematic), laid out
    at the 6.5 in text width with every label inside its box and no text below 7 pt."""
    F, FS = 7.5, 7                                      # formula and label sizes (pt at final size)
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 6.3))
    for ax in axes.flat:
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 9)
        ax.axis('off')
    tint_b, tint_o = '#EEF3F9', '#FBEEE3'

    def box(ax, x, y, w, h, text, fc='white'):
        _box(ax, x, y, w, h, text, fc, fs=FS)

    def title(ax, t):
        ax.text(0, 9, t, fontsize=8.5, fontweight='bold', va='top')

    # (a) frozen versus re-fitted readers
    ax = axes[0, 0]
    title(ax, '(a) Frozen versus re-fitted readers')
    rows = ((6.4, '$x$\noriginal', 'reader $w$\nfitted on $x$', tint_b, r'$A_x=\mathrm{AUROC}(w^\top x)$'),
            (4.0, '$\\hat{x}$\nreconstruction', 'same $w$,\nfrozen', tint_b,
             '$G_{\\mathrm{frz}}=A_x-$\n$\\mathrm{AUROC}(w^\\top\\hat{x})$'),
            (1.6, '$\\hat{x}$ of training\nstatements', "reader $w'$\nre-fitted on $\\hat{x}$", tint_o,
             "$G_{\\mathrm{refit}}=A_x-$\n$\\mathrm{AUROC}(w'^\\top\\hat{x})$"))
    for y, l1, l2, tint, f in rows:
        box(ax, 0.0, y, 3.5, 1.3, l1)
        box(ax, 4.2, y, 3.3, 1.3, l2, tint)
        _arrow(ax, (3.5, y + 0.65), (4.2, y + 0.65))
        ax.text(7.8, y + 0.65, f, fontsize=F, va='center')
    _arrow(ax, (5.85, 6.4), (5.85, 5.3), ls='--')
    ax.text(6, 0.55, 'frozen: is $\\hat{x}$ where the original reader looks?\nre-fitted: is the label still decodable?',
            ha='center', va='center', fontsize=FS, color=GREY)

    # (b) three ways to match a PCA reference
    ax = axes[0, 1]
    title(ax, '(b) Three ways to match a PCA reference')
    d, x0, x1, y = 768, 0.5, 11.5, 4.9
    sx = lambda k: x0 + (x1 - x0) * k / d  # noqa: E731
    ax.plot([x0, x1], [y, y], color='black', lw=.9)
    for xx in (x0, x1):
        ax.plot([xx, xx], [y - .15, y + .15], color='black', lw=.9)
    ax.text(x0, y - .55, '0', ha='center', va='top', fontsize=FS)
    ax.text(x1, y - .55, f'$d={d}$', ha='center', va='top', fontsize=FS)
    ax.add_patch(Rectangle((sx(54), y - .15), sx(128) - sx(54), .3, color=GREEN))
    ax.add_patch(Rectangle((sx(298), y - .15), sx(519) - sx(298), .3, color=ORANGE))
    ax.add_patch(Polygon([(sx(128) - .15, y + .18), (sx(128) + .15, y + .18), (sx(128), y - .18)], color=BLUE))
    ax.text(sx(91), 7.3, 'task-level L0\n$k=54$–128', ha='center', fontsize=FS, color=GREEN)
    ax.text(sx(408), 7.3, 'equal reconstruction\nerror, $k=298$–519', ha='center', fontsize=FS, color=ORANGE)
    ax.text(sx(128) + 0.3, 5.6, 'equal active budget, $k=128$', ha='left', fontsize=FS, color=BLUE)
    ax.text(6, 2.95, 'PCA basis $U_k$ fitted on OWT activations:\n'
                     r'$\hat{x}_{\mathrm{PCA}}=\bar{x}+U_kU_k^\top(x-\bar{x})$', ha='center', va='center', fontsize=F)
    ax.text(6, 1.35, r'compared: $G^{\mathrm{SAE}}_{\mathrm{refit}}-G^{\mathrm{PCA}}_{\mathrm{refit}}$'
                     '\n(lower favours the SAE)', ha='center', va='center', fontsize=F)
    ax.text(6, 0.2, 'each SAE activates about 128 latents per token on OWT', ha='center', fontsize=FS, color=GREY)

    # (c) norm-matched random-error control
    ax = axes[1, 0]
    title(ax, '(c) Norm-matched random-error control')
    ax.text(0, 7.9, '$u$: uniform random unit direction;\nboth perturbations have norm $\\Vert e\\Vert$', fontsize=FS,
            color=GREY, va='top')
    o, x, xh = np.array([0.6, 2.2]), np.array([8.0, 3.6]), np.array([6.6, 4.9])
    xr = x + np.array([0.95, 1.1])
    circle = (ax, tuple(x), np.linalg.norm(xh - x))
    _arrow(ax, tuple(o), tuple(x))
    _arrow(ax, tuple(o), tuple(xh), color=BLUE)
    _arrow(ax, tuple(o), tuple(xr), color=YELLOW)
    ax.plot(*zip(x, xh), ls=':', color=BLUE, lw=.9)
    ax.plot(*zip(x, xr), ls=':', color=YELLOW, lw=.9)
    ax.text(*(x + [0.15, -0.55]), '$x$', fontsize=8)
    ax.text(*(xh + [-2.4, 0.35]), r'$\hat{x}=x-e$', fontsize=F, color=BLUE)
    ax.text(*(xr + [-0.9, 0.45]), r'$\tilde{x}=x+\Vert e\Vert\,u$', fontsize=F, color=YELLOW)
    ax.text(0, 0.9, r'ratio $\rho=\Delta\mathrm{CE}(\hat{x})\,/\,\Delta\mathrm{CE}(\tilde{x})$;'
                    '\n$\\rho>1$: the SAE error is more harmful\nthan a random error of the same size', fontsize=F,
            va='center')

    # (d) causal patching and its decomposition
    ax = axes[1, 1]
    title(ax, '(d) Causal patching and its decomposition')
    box(ax, 0.0, 6.3, 4.5, 1.3, 'honest prompt\n$x_H=\\hat{x}_H+e_H$', tint_b)
    box(ax, 0.0, 4.4, 4.5, 1.3, 'dishonest prompt\n$x_U=\\hat{x}_U+e_U$', tint_o)
    ax.text(5.0, 7.6, r'$\Delta=x_H-x_U=\Delta_{\mathrm{rec}}+\Delta_{\mathrm{err}}$', fontsize=F, va='center')
    ax.text(5.0, 6.9, r'$\Delta_{\mathrm{rec}}=\hat{x}_H-\hat{x}_U$', fontsize=F, va='center')
    ax.text(5.0, 6.2, r'$\Delta_{\mathrm{err}}=e_H-e_U$', fontsize=F, va='center')
    box(ax, 5.3, 4.5, 6.7, 1.1, 'run with $x_U+v$ at $(\\ell,\\mathrm{pos})$')
    _arrow(ax, (4.5, 5.05), (5.3, 5.05))
    ax.text(0, 3.4, r'$T(v)=\mathrm{KL}(p_H\Vert p_U)-\mathrm{KL}(p_H\Vert p_{U+v})$  (restoration, nats)',
            fontsize=F, va='center')
    ax.text(0, 2.6, r'preservation $=T(\Delta_{\mathrm{rec}})/T(\Delta)$', fontsize=F, va='center')
    ax.text(0, 1.8, r'interaction $I=T(\Delta)-T(\Delta_{\mathrm{rec}})-T(\Delta_{\mathrm{err}})$', fontsize=F,
            va='center')
    ax.text(0, 0.05, 'the error term is kept: every patch adds one vector\nto $x_U$ (not mediation)', fontsize=FS,
            color=GREY, va='bottom')
    fig.tight_layout(w_pad=2.0, h_pad=1.5)
    cax, centre, r = circle
    bb = cax.get_window_extent()
    ratio = (bb.width / 12) / (bb.height / 9)
    cax.add_patch(Ellipse(centre, 2 * r, 2 * r * ratio, fill=False, ls='--', lw=.7, color=GREY))
    save(fig, out, 'fig_methods')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--set', choices=['recovered', 'journal'], default='recovered',
                    help='recovered: the layouts of the recovered 45-page manuscript; journal: the restructured '
                         'manuscript (simplified Fig. 1, 2 x 2 Figs. 6 and 8, one reader term, no embedded titles)')
    ap.add_argument('--publication', action='store_true',
                    help='Type 42 fonts and vector heatmap / colour bars (Neural Networks artwork requirements)')
    ap.add_argument('--out-dir', type=Path, default=None,
                    help='new output folder (default research_paper/figures_regenerated or research_paper/Latex_Fig_journal); '
                         'must not exist (the recovered originals are never overwritten)')
    args = ap.parse_args()
    journal = args.set == 'journal'
    out = (args.out_dir or REPO / ('research_paper/Latex_Fig_journal' if journal else
                                   'research_paper/figures_regenerated')).resolve()
    if out.exists():
        sys.exit(f'STOP: {out} already exists; refusing to overwrite. Use --out-dir for a new folder.')
    out.mkdir(parents=True)
    if journal:
        matplotlib.figure.Figure.savefig = _journal_savefig
    if args.publication:
        if not journal:
            sys.exit('--publication requires --set journal')
        global PUBLICATION
        PUBLICATION = True

    fig_framework_journal(out) if journal else fig_framework(out)
    plt.rcParams.update({'font.size': 8, 'svg.fonttype': 'none', 'font.family': 'DejaVu Sans'})
    # Fig. 2: the journal set uses a layout drawn for the text width (the recovered layout has no room for 7 pt type)
    fig_methods_journal(out) if journal else fig_methods(out)
    fig_crossmodel(out, grid=journal)
    fig_scaling(out, grid=journal)

    art = load_module(ARTIFACTS, 'build_paper_artifacts')
    art.FIG = out                                   # figures only; the table writers are not called
    plt.rcParams.update({'font.size': 8, 'svg.fonttype': 'none'})
    if journal:
        fig_recon_behaviour_journal(art, out)
        fig_m2_journal(art, out)
        fig_causal_journal(art, out)
        plain = (art.fig_impl, art.fig_rlm, art.fig_e3)
    else:
        plain = (art.fig_recon_behaviour, art.fig_m2, art.fig_m3, art.fig_m4, art.fig_impl, art.fig_rlm, art.fig_e3)
    for f in plain:
        f()
        print(out / f.__name__)
    if journal:   # the two Gemma manuscript figures, redrawn for print from the same verified inputs
        gemma_journal(out)
        return
    # Gemma figures: same plotting code as scripts/gemma/04_pile_gemma_scope_figures.py, saved as vector PDF
    gem = load_module(GEMMA, 'gemma_figures')
    gem.FIGURES = [f.replace('.png', '.pdf') for f in gem.FIGURES]
    gem.SAVE_KW = dict(facecolor=gem.SURFACE, metadata={'CreationDate': None, 'ModDate': None})
    argv, sys.argv = sys.argv, [str(GEMMA), '--out-dir', str(out / 'gemma')]
    try:
        gem.main()
    finally:
        sys.argv = argv

if __name__ == '__main__':
    main()
