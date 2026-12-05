"""List the non-trivial numbers in the report prose (sections/*.tex, excluding \\input tables) that are not in the claims
ledger, per section. Non-trivial: any decimal, or an integer above 26 that is not a year. Writes
verification/number_coverage.md. A number missing from the ledger is not necessarily unverified (it may be a sample
size, a hyperparameter or a value repeated from a ledgered sentence); the list is the work queue for manual checking.
Usage (repository root): python reports/Latex_report/scripts/number_coverage.py
"""
import collections
import csv
import re
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1]


def main():
    led = collections.defaultdict(set)
    for r in csv.DictReader((REPORT / 'verification' / 'claims_ledger.csv').open(encoding='utf-8')):
        led[r['section']].add(r['printed'].replace('$-$', '-').lstrip('+-'))
    lines = ['# Number coverage of the report prose', '']
    tot = unc = 0
    for f in sorted((REPORT / 'sections').glob('*.tex')):
        sec = f.stem
        s = f.read_text(encoding='utf-8')
        s = re.sub(r'%.*', '', s)
        s = re.sub(r'\\(ref|label|cite[pt]?|citealp|url|input|includegraphics)(\[[^\]]*\])?\{[^}]*\}', '', s)
        nums = [n.replace('{,}', '') for n in re.findall(r'(?<![\w.])-?\d+(?:\{,\}\d{3})*(?:\.\d+)?', s)]
        cand = [x for x in nums if '.' in x or (abs(float(x)) > 26 and not re.fullmatch(r'-?20\d\d', x))]
        known = led[sec]
        miss = sorted({x.lstrip('-') for x in cand if x.lstrip('-') not in known}, key=float)
        tot += len(cand)
        unc += sum(1 for x in cand if x.lstrip('-') not in known)
        lines.append(f'* **{sec}**: {len(cand)} non-trivial numbers; not in ledger ({len(miss)} distinct): ' + ', '.join(miss))
    lines.insert(2, f'Total non-trivial number occurrences: {tot}; occurrences not in the ledger: {unc}.\n')
    (REPORT / 'verification' / 'number_coverage.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
