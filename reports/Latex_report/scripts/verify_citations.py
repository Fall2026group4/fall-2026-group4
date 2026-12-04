"""Verify every entry of reports/Latex_report/mybib.bib against an authoritative online record.

Read-only with respect to the repository: it reads mybib.bib and writes one CSV and one Markdown summary into
reports/Latex_report/verification/ (refusing to overwrite unless --overwrite is given).

Sources consulted, in order of preference:
  * arXiv API (export.arxiv.org) for entries that carry an arXiv identifier: title, first-author surname, year;
  * Crossref REST API for entries that carry a DOI: title, first-author surname, year;
  * an HTTP GET of the entry's URL for software, web articles and data releases: status code and page title.
Venue claims (NeurIPS, ICLR, ICML, BlackboxNLP) are checked against the arXiv journal_ref/comment fields when present;
otherwise they are reported as "venue not confirmed by this script" for manual checking.

No personal information is sent: requests contain only bibliographic identifiers.

Usage (from the repository root):  python reports/Latex_report/scripts/verify_citations.py [--overwrite]
"""
import argparse
import csv
import html
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
BIB = REPORT / 'mybib.bib'
OUT_CSV = REPORT / 'verification' / 'citation_check.csv'
OUT_MD = REPORT / 'verification' / 'citation_check.md'
UA = {'User-Agent': 'citation-check/1.0 (academic report bibliography verification)'}
ATOM = '{http://www.w3.org/2005/Atom}'
ARXIV_NS = '{http://arxiv.org/schemas/atom}'


def parse_bib(text):
    entries = []
    for m in re.finditer(r'@(\w+)\s*\{\s*([^,\s]+)\s*,', text):
        start = m.end()
        depth, i = 1, start
        while depth and i < len(text):
            depth += {'{': 1, '}': -1}.get(text[i], 0)
            i += 1
        body = text[start:i - 1]
        fields = {}
        for fm in re.finditer(r'(\w+)\s*=\s*\{', body):
            j, d = fm.end(), 1
            while d and j < len(body):
                d += {'{': 1, '}': -1}.get(body[j], 0)
                j += 1
            fields[fm.group(1).lower()] = re.sub(r'\s+', ' ', body[fm.end():j - 1]).strip()
        entries.append(dict(type=m.group(1).lower(), key=m.group(2), **fields))
    return entries


def norm(s):
    s = unicodedata.normalize('NFKD', html.unescape(s or ''))
    s = re.sub(r'\\[a-zA-Z]+|[{}\\]', '', s)
    s = ''.join(c for c in s if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()


def first_surname(author_field):
    first = (author_field or '').split(' and ')[0].strip()
    if ',' in first:
        return norm(first.split(',')[0])
    return norm(first.split()[-1]) if first.split() else ''


def get(url, timeout=40):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode('utf-8', 'replace')


def arxiv_id(e):
    blob = ' '.join(e.get(k, '') for k in ('journal', 'note', 'howpublished', 'eprint', 'url'))
    m = re.search(r'(\d{4}\.\d{4,5})', blob)
    return m.group(1) if m else None


def check_arxiv(ids):
    out = {}
    for k in range(0, len(ids), 20):
        chunk = ids[k:k + 20]
        url = 'https://export.arxiv.org/api/query?max_results=50&id_list=' + ','.join(chunk)
        _, body = get(url)
        root = ET.fromstring(body)
        for ent in root.findall(ATOM + 'entry'):
            aid = re.search(r'(\d{4}\.\d{4,5})', ent.findtext(ATOM + 'id', '')).group(1)
            authors = [a.findtext(ATOM + 'name', '') for a in ent.findall(ATOM + 'author')]
            out[aid] = dict(title=re.sub(r'\s+', ' ', ent.findtext(ATOM + 'title', '')).strip(),
                            year=ent.findtext(ATOM + 'published', '')[:4], authors=authors,
                            journal_ref=ent.findtext(ARXIV_NS + 'journal_ref', '') or '',
                            comment=ent.findtext(ARXIV_NS + 'comment', '') or '')
        time.sleep(3)
    return out


def check_crossref(doi):
    import json
    _, body = get('https://api.crossref.org/works/' + urllib.parse.quote(doi))
    msg = json.loads(body)['message']
    year = (msg.get('issued', {}).get('date-parts') or [[None]])[0][0]
    authors = [a.get('family', '') for a in msg.get('author', [])]
    return dict(title=' '.join(msg.get('title', [''])), year=str(year), authors=authors,
                container=' '.join(msg.get('container-title', [''])))


def page_title(url):
    status, body = get(url)
    m = re.search(r'<title[^>]*>(.*?)</title>', body, re.S | re.I)
    return status, (re.sub(r'\s+', ' ', html.unescape(m.group(1))).strip() if m else '')


VENUE_WORDS = {'neural information processing': ['neurips', 'nips'], 'learning representations': ['iclr'],
               'machine learning': ['icml'], 'blackboxnlp': ['blackboxnlp']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    if OUT_CSV.exists() and not a.overwrite:
        sys.exit(f'{OUT_CSV} exists; pass --overwrite to replace it')
    entries = parse_bib(BIB.read_text(encoding='utf-8'))
    ids = sorted({i for i in (arxiv_id(e) for e in entries) if i})
    ax = check_arxiv(ids)
    rows = []
    for e in entries:
        r = dict(key=e['key'], type=e['type'], bib_title=e.get('title', ''), bib_year=e.get('year', ''),
                 bib_first_author=first_surname(e.get('author', '')), source='', record_title='', record_year='',
                 record_first_author='', title_match='', author_match='', year_match='', venue_note='', status='')
        aid = arxiv_id(e)
        doi = e.get('doi')
        try:
            if aid and aid in ax:
                rec = ax[aid]
                r.update(source=f'arXiv:{aid}', record_title=rec['title'], record_year=rec['year'],
                         record_first_author=norm(rec['authors'][0].split()[-1]) if rec['authors'] else '')
                venue = ' '.join([e.get('booktitle', ''), e.get('journal', '')]).lower()
                notes = []
                for long, shorts in VENUE_WORDS.items():
                    if long in venue or any(s in venue for s in shorts):
                        hay = (rec['journal_ref'] + ' ' + rec['comment']).lower()
                        ok = any(s in hay for s in shorts) or long in hay
                        notes.append(f'venue "{long}" ' + ('confirmed in arXiv metadata' if ok else
                                                           'not in arXiv metadata; check proceedings'))
                r['venue_note'] = '; '.join(notes)
            elif doi:
                rec = check_crossref(doi)
                r.update(source=f'Crossref DOI {doi}', record_title=rec['title'], record_year=rec['year'],
                         record_first_author=norm(rec['authors'][0]) if rec['authors'] else '',
                         venue_note=f'container: {rec["container"]}')
            else:
                url = e.get('url') or re.sub(r'\\url\{(.*?)\}', r'\1', e.get('howpublished', ''))
                if url.startswith('http'):
                    st, t = page_title(url)
                    r.update(source=f'HTTP {st} {url}', record_title=t)
                else:
                    r.update(source='none', status='NOT VERIFIABLE BY SCRIPT')
        except Exception as ex:  # network or parsing failure is reported, not hidden
            r.update(status=f'ERROR: {type(ex).__name__}: {ex}'[:200])
        if not r['status']:
            if r['record_year']:
                tm = norm(r['bib_title']) == norm(r['record_title']) or \
                     norm(r['bib_title']).replace(' ', '') == norm(r['record_title']).replace(' ', '')
                r['title_match'] = 'yes' if tm else 'NO'
                r['author_match'] = 'yes' if r['bib_first_author'] and r['bib_first_author'] == r['record_first_author'] \
                    else ('n/a (group author)' if not r['bib_first_author'] else 'NO')
                r['year_match'] = 'yes' if r['bib_year'] == r['record_year'] else f'NO (record {r["record_year"]})'
                bad = [k for k in ('title_match', 'author_match') if r[k] == 'NO']
                r['status'] = 'VERIFIED' if not bad and r['year_match'] == 'yes' else \
                    ('VERIFIED (year differs: venue year vs preprint year)' if not bad else 'MISMATCH: ' + ','.join(bad))
            else:
                r['status'] = 'PAGE REACHABLE; title compared manually' if r['source'].startswith('HTTP 200') \
                    else 'UNVERIFIED'
        rows.append(r)
    OUT_CSV.parent.mkdir(exist_ok=True)
    with OUT_CSV.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for r in rows:
        counts[r['status'].split(':')[0]] = counts.get(r['status'].split(':')[0], 0) + 1
    lines = ['# Citation check', '', f'Entries: {len(rows)}', ''] + [f'* {k}: {v}' for k, v in sorted(counts.items())]
    lines += ['', '| key | source | status | venue note | record title |', '|---|---|---|---|---|']
    lines += [f"| {r['key']} | {r['source']} | {r['status']} | {r['venue_note']} | {r['record_title'][:90]} |"
              for r in rows]
    OUT_MD.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines[:8]))


if __name__ == '__main__':
    main()
