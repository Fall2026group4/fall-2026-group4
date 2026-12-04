"""Render the repository's SAE-faithfulness architecture diagram as a print PDF (black ink on white) for the report.

The element list is imported unchanged from architecture/diagrams/build_sae_architecture.py (importing it writes
nothing; that script only writes files under __main__). The drawing code mirrors its render_mpl() with the two colours
swapped. Output: reports/Latex_report/fig/gen/fig_architecture.pdf (refuses to overwrite without --overwrite).
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / 'architecture' / 'diagrams' / 'build_sae_architecture.py'
OUT = Path(__file__).resolve().parents[1] / 'fig' / 'gen' / 'fig_architecture.pdf'
INK, PAPER = '#000000', '#FFFFFF'


def main():
    if OUT.exists() and '--overwrite' not in sys.argv:
        sys.exit(f'{OUT} exists; pass --overwrite')
    spec = importlib.util.spec_from_file_location('arch', SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(m.W / 100, m.H / 100), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, m.W)
    ax.set_ylim(m.H, 0)
    ax.axis('off')
    for e in m.E:
        if e['k'] == 'rect':
            fill = PAPER if e['fill'] == m.BG else e['fill']
            ax.add_patch(Rectangle((e['x'], e['y']), e['w'], e['h'], fc=fill, ec=INK, lw=e['lw']))
            n = len(e['lines'])
            if n:
                sizes = [s for _, s, _ in e['lines']]
                gaps = [max(a, b) * 1.75 for a, b in zip(sizes, sizes[1:])]
                y = e['y'] + e['h'] / 2 - sum(gaps) / 2
                for i, (s, sz, b) in enumerate(e['lines']):
                    ax.text(e['x'] + e['w'] / 2, y, s, color=INK, fontsize=sz, ha='center', va='center',
                            fontweight='bold' if b else 'normal')
                    if i < n - 1:
                        y += gaps[i]
        elif e['k'] == 'poly':
            ax.add_patch(Polygon(e['pts'], closed=True, fc=PAPER, ec=INK, lw=e['lw']))
            cx = sum(p[0] for p in e['pts']) / 4
            cy = sum(p[1] for p in e['pts']) / 4
            for i, (s, sz, b) in enumerate(e['label']):
                ax.text(cx, cy - 12 + i * 26, s, color=INK, fontsize=sz, ha='center', va='center',
                        fontweight='bold' if b else 'normal')
        elif e['k'] == 'text':
            ax.text(e['x'], e['y'], e['s'], color=INK, fontsize=e['size'], ha=e['ha'], va='center',
                    fontweight='bold' if e['bold'] else 'normal')
        elif e['k'] == 'arrow':
            pts = e['pts']
            for a, b in zip(pts[:-2], pts[1:-1]):
                ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=e['lw'], solid_capstyle='butt')
            ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>' if e['head'] else '-', mutation_scale=14,
                                         color=INK, lw=e['lw'], shrinkA=0, shrinkB=0))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor=PAPER, metadata={'CreationDate': None})
    print('wrote', OUT)


if __name__ == '__main__':
    main()
