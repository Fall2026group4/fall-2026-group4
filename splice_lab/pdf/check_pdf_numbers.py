#!/usr/bin/env python3
"""Assert that every number in the Splice Lab PDF is traceable (plan §11 rules; the PDF counterpart of gate G15).

1. main.tex contains no hand-typed result numbers: no decimal literal, and no percentage except protocol constants.
2. research.json is exactly reproducible from the committed result files (export_research.py rerun in memory).
3. Generated values agree with the manuscript's own tables (research_paper/Latex/tables), at the manuscript's
   rounding: EV, ΔCE, causal share, the M5 before/after values and the Gemma table.
4. Every \\V{key} used in main.tex is defined in generated/values.tex.

Run from the repository root after build_pdf.py:  python splice_lab/pdf/check_pdf_numbers.py
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PDF = REPO / 'splice_lab/pdf'
TAB = REPO / 'research_paper/Latex/tables'
ALLOWED_PERCENT = {'10\\,\\%'}          # protocol: architectures compared within 10 % of the L0 target
fails, n_checks = [], 0


def check(ok, msg):
    global n_checks
    n_checks += 1
    if not ok:
        fails.append(msg)


tex = (PDF / 'main.tex').read_text()
body = re.sub(r'%.*', '', tex)
for m in re.finditer(r'(?<![\w{\\])\d+\.\d+(?!\d)(?!\s*(?:\\linewidth|\\textwidth|pt|cm|em))', body):  # layout dims allowed
    check(False, f'typed decimal in main.tex: {m.group(0)!r} at offset {m.start()}')
for m in re.finditer(r'\d+\s*\\,?\\%', body):
    check(m.group(0) in ALLOWED_PERCENT, f'typed percentage in main.tex: {m.group(0)!r}')

values = dict(re.findall(r'\\csname v@(.+?)\\endcsname\{(.*)\}', (PDF / 'generated/values.tex').read_text()))
for key in set(re.findall(r'\\V\{([^}]+)\}', body)):
    check(key in values, f'undefined value {key}')

spec = importlib.util.spec_from_file_location('export', REPO / 'splice_lab/scripts/export_research.py')
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)
fresh = {'layers': ex.layer_matrix(), 'within_layer': ex.within_layer(), 'methods': ex.methods(), 'gemma': ex.gemma(),
         'reference_distribution': ex.reference_distribution()}
saved = json.loads((REPO / 'splice_lab/data/research.json').read_text())
for k, v in fresh.items():
    check(json.loads(json.dumps(v, ensure_ascii=False)) == saved[k], f'research.json section {k} does not reproduce')
for path, digest in saved['sources'].items():
    check(ex.sha256(path) == digest, f'source changed since export: {path}')

# manuscript cross-checks
ARCHS = ('relu', 'topk', 'jumprelu')
rec = (TAB / 't_reconstruction.tex').read_text()
spl = (TAB / 't_splice.tex').read_text()
for L in (1, 3, 8, 11):
    ev = re.search(rf'^{L} & (\S+)\$\\pm\$\S+ & (\S+)\$\\pm\$\S+ & (\S+)\$\\pm\$', rec, re.M).groups()
    dce = re.search(rf'^{L} & (\S+) & (\S+) & (\S+) &', spl, re.M).groups()
    for a, e, d in zip(ARCHS, ev, dce):
        check(values[f'ev-L{L}-{a}'] == e, f'EV L{L} {a}: {values[f"ev-L{L}-{a}"]} vs manuscript {e}')
        check(values[f'delta_ce-L{L}-{a}'] == d, f'dCE L{L} {a}: {values[f"delta_ce-L{L}-{a}"]} vs manuscript {d}')
m4 = (TAB / 't_m4.tex').read_text()
for site, L in (('L1 persona slot', 1), ('L8 final token', 8), ('L11 final token', 11)):
    block = m4.split(site)[1]
    shares = re.findall(r'& (\d\.\d{3})\$\\pm\$', block)[:3]
    for a, s in zip(ARCHS, shares):
        check(values[f'causal_share-L{L}-{a}'] == s, f'causal L{L} {a}: {values[f"causal_share-L{L}-{a}"]} vs {s}')
m5 = (TAB / 't_m5.tex').read_text()
for cid, mid in (('C1', 'scaled'), ('K1', 'klfinetune')):
    sect = m5.split(f'\n{cid} & ')[1].split('\\midrule')[0]
    for L, metric, before, after in re.findall(r'L(\d+) & (OWT NMSE|spliced \$\\Delta\$CE) \$\\downarrow\$ & (\S+) & (\S+) &', sect):
        key = f"{mid}-{'OWTNMSE' if metric == 'OWT NMSE' else 'SpliceddCE'}-L{L}-topk"
        check(abs(float(values[key + '-before']) - float(before)) < 6e-5, f'M5 {key} before {values[key + "-before"]} vs {before}')
        check(abs(float(values[key + '-after']) - float(after)) < 6e-5, f'M5 {key} after {values[key + "-after"]} vs {after}')
m6 = (TAB / 't_m6.tex').read_text()
for L in (5, 12, 19):
    row = re.search(rf'^{L} & .*? & .*? & (\S+) \[.*?\] & (\S+) \[', m6, re.M).groups()
    check(values[f'g-dce-L{L}'] == row[0], f'Gemma dCE L{L}')
    check(values[f'g-dcer-L{L}'] == row[1], f'Gemma random dCE L{L}')

print(f'{n_checks - len(fails)}/{n_checks} checks passed')
for f in fails:
    print('  FAIL', f)
sys.exit(1 if fails else 0)
