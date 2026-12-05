"""Check numerical claims of the journal manuscript against committed result files (manuscript revision 2026-12-01).

Adapted from reports/Latex_report/scripts/check_report_numbers.py (branch report/final-capstone-report). Reads
research_paper/verification/claims_ledger.csv. Each row gives:
  id        ledger id
  file      manuscript file relative to research_paper/Latex, without .tex (e.g. sections/05_results)
  text      a verbatim snippet of the manuscript containing the number (checked to occur in that file after whitespace
            and LaTeX-spacing normalisation)
  printed   the number as printed
  source    committed file the number comes from (repository-relative)
  kind      'compute': `expr` is evaluated and compared with `printed` at the printed precision;
            'doc': `expr` (or `printed`) must occur verbatim in the source document
  expr      Python expression; names: D (loaded source), c(path), j(path), v(df, query, col), np, pd
  scale     optional multiplier applied to the computed value
  note      free text
Writes research_paper/verification/claims_check.csv and claims_check.md. Exit code 1 if any row fails.
Read-only outside research_paper/verification/. Run from the repository root:
  python research_paper/verification/check_manuscript_numbers.py
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LATEX = HERE.parent / 'Latex'
ROOT = HERE.parents[1]
LEDGER = HERE / 'claims_ledger.csv'
OUT_CSV = HERE / 'claims_check.csv'
OUT_MD = HERE / 'claims_check.md'
_cache = {}


def c(path):
    p = ROOT / path
    if p not in _cache:
        _cache[p] = pd.read_csv(p)
    return _cache[p]


def j(path):
    p = ROOT / path
    if p not in _cache:
        _cache[p] = json.loads(p.read_text(encoding='utf-8'))
    return _cache[p]


def v(df, query, col):
    s = df.query(query)[col]
    if len(s) != 1:
        raise ValueError(f'query {query!r} matched {len(s)} rows')
    return float(s.iloc[0])


def norm_tex(s):
    s = s.replace('{,}', ',').replace('\\,', ' ').replace('$', '').replace('~', ' ')
    s = s.replace('--', '-').replace('\\%', '%')
    return re.sub(r'\s+', ' ', s)


def printed_value(p):
    t = p.replace('{,}', '').replace(',', '').replace('$-$', '-').replace('−', '-').strip()
    return float(t), (len(t.split('.')[1]) if '.' in t else 0)


def main():
    rows = list(csv.DictReader(LEDGER.open(encoding='utf-8')))
    tex, results = {}, []
    for r in rows:
        status, computed, detail = 'PASS', '', ''
        f = LATEX / f"{r['file']}.tex"
        if f not in tex:
            tex[f] = norm_tex(f.read_text(encoding='utf-8'))
        if norm_tex(r['text']) not in tex[f]:
            status, detail = 'FAIL', 'text not found in manuscript file'
        try:
            if r['kind'] == 'compute':
                src = ROOT / r['source']
                D = c(r['source']) if src.suffix == '.csv' else (j(r['source']) if src.suffix == '.json' else None)
                x = eval(r['expr'], {'D': D, 'c': c, 'j': j, 'v': v, 'np': np, 'pd': pd, 'abs': abs, 'min': min,
                                     'max': max, 'len': len, 'sum': sum, 'float': float, 'int': int})
                x = float(x) * float(r.get('scale') or 1)
                pv, nd = printed_value(r['printed'])
                computed = f'{x:.6g}'
                if not math.isclose(round(x, nd), pv, abs_tol=1e-9) and abs(x - pv) > 0.5 * 10 ** (-nd) + 1e-9:
                    status, detail = 'FAIL', f'computed {x:.6g} vs printed {pv}'
            elif r['kind'] == 'doc':
                needle = r['expr'] or r['printed']
                if needle not in (ROOT / r['source']).read_text(encoding='utf-8', errors='replace'):
                    status, detail = 'FAIL', f'{needle!r} not found in source'
                computed = 'present' if status == 'PASS' else ''
            else:
                status, detail = 'FAIL', 'unknown kind'
        except Exception as e:  # report every failure
            status, detail = 'FAIL', f'{type(e).__name__}: {e}'[:200]
        results.append(dict(id=r['id'], file=r['file'], printed=r['printed'], computed=computed, status=status,
                            kind=r['kind'], source=r['source'], detail=detail))
    with OUT_CSV.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    n_pass = sum(r['status'] == 'PASS' for r in results)
    n_doc = sum(r['kind'] == 'doc' for r in results)
    lines = ['# Manuscript claims check', '',
             f'Rows: {len(results)}; PASS: {n_pass}; FAIL: {len(results) - n_pass}; recomputed from result files: '
             f'{len(results) - n_doc}; traced to a committed document: {n_doc}', '']
    fails = [r for r in results if r['status'] != 'PASS']
    if fails:
        lines += ['## Failures', '', '| id | file | printed | detail |', '|---|---|---|---|']
        lines += [f"| {r['id']} | {r['file']} | {r['printed']} | {r['detail']} |" for r in fails]
    OUT_MD.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
