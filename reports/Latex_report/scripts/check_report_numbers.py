"""Check the numerical claims of the final report against committed result files.

Reads reports/Latex_report/verification/claims_ledger.csv. Each row gives:
  id, section    -- ledger id and the report section file (sections/<section>.tex)
  report_text    -- a verbatim snippet of the report that contains the number (checked to occur in that file)
  printed        -- the number exactly as printed in the report
  source         -- committed file the number comes from (repository-relative)
  kind           -- 'compute': `expr` is evaluated and compared with `printed` at the printed precision;
                    'doc': `printed` (or `expr`, if given, as a literal string) must occur in the source document
                    (used for numbers documented only in the results README or journal, e.g. hardware run times)
  expr           -- Python expression; names available: D (the loaded source), c(path), j(path), v(df, query, col),
                    np, pd. Paths are repository-relative.
  scale          -- optional multiplier applied to the computed value (e.g. 100 for percentages)
  note           -- free text
Outputs verification/claims_check.csv (per row) and verification/claims_check.md (summary). Exit code 1 if any row fails.
Read-only with respect to the repository outside verification/.
Usage (repository root): python reports/Latex_report/scripts/check_report_numbers.py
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
REPORT = HERE.parent
ROOT = REPORT.parents[1]
LEDGER = REPORT / 'verification' / 'claims_ledger.csv'
OUT_CSV = REPORT / 'verification' / 'claims_check.csv'
OUT_MD = REPORT / 'verification' / 'claims_check.md'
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
    tex = {}
    results = []
    for r in rows:
        status, computed, detail = 'PASS', '', ''
        sec = REPORT / 'sections' / f"{r['section']}.tex"
        if sec not in tex:
            tex[sec] = norm_tex(sec.read_text(encoding='utf-8'))
        snippet = r['report_text'].replace('\\n', ' ')  # a literal \n in the ledger marks a source line break
        if norm_tex(snippet) not in tex[sec]:
            status, detail = 'FAIL', 'report_text not found in section'
        try:
            if r['kind'] == 'compute':
                src = ROOT / r['source']
                D = c(r['source']) if src.suffix == '.csv' else (j(r['source']) if src.suffix == '.json' else None)
                x = eval(r['expr'], {'D': D, 'c': c, 'j': j, 'v': v, 'np': np, 'pd': pd, 'abs': abs, 'min': min,
                                     'max': max, 'len': len, 'sum': sum, 'float': float, 'int': int})
                x = float(x) * float(r.get('scale') or 1)
                pv, nd = printed_value(r['printed'])
                computed = f'{x:.6g}'
                tol = 0.5 * 10 ** (-nd) + 1e-9
                if not math.isclose(round(x, nd), pv, abs_tol=1e-9) and abs(x - pv) > tol:
                    status, detail = 'FAIL', f'computed {x:.6g} vs printed {pv}'
            elif r['kind'] == 'doc':
                needle = r['expr'] or r['printed']
                text = (ROOT / r['source']).read_text(encoding='utf-8', errors='replace')
                if needle not in text:
                    status, detail = 'FAIL', f'{needle!r} not found in source'
                computed = 'present' if status == 'PASS' else ''
            else:
                status, detail = 'FAIL', 'unknown kind'
        except Exception as e:  # report every failure; never hide one
            status, detail = 'FAIL', f'{type(e).__name__}: {e}'[:200]
        results.append(dict(id=r['id'], section=r['section'], printed=r['printed'], computed=computed, status=status,
                            kind=r['kind'], source=r['source'], detail=detail))
    with OUT_CSV.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    n_pass = sum(r['status'] == 'PASS' for r in results)
    n_doc = sum(r['kind'] == 'doc' for r in results)
    lines = ['# Claims check', '', f'Rows: {len(results)}; PASS: {n_pass}; FAIL: {len(results) - n_pass}; '
             f'computed from result files: {len(results) - n_doc}; traced to a committed document: {n_doc}', '']
    fails = [r for r in results if r['status'] != 'PASS']
    if fails:
        lines += ['## Failures', '', '| id | section | printed | detail |', '|---|---|---|---|']
        lines += [f"| {r['id']} | {r['section']} | {r['printed']} | {r['detail']} |" for r in fails]
    OUT_MD.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
