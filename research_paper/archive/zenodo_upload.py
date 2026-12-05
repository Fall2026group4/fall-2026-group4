#!/usr/bin/env python3
"""SUPERSEDED 2026-12-04 by docs/checkpoint_release/zenodo_upload.sh (PR #67); kept as a record, do not use.

Guarded Zenodo uploader for the checkpoint archive (prepared 2026-12-01; NEVER run as part of a build or test).

Default is a DRY RUN that only checks the local package. Nothing is sent unless --execute is given, and nothing is
published unless --publish and --confirm-publish <deposition id> are both given and the operator types PUBLISH.

Credentials: read only from the environment variable ZENODO_TOKEN (never from a file, never printed). Use a token with
scope deposit:write for uploading; deposit:actions is needed only for publishing.

Safeguards
  * the package directory must contain ARCHIVE_SHA256SUMS; every listed file must exist with a matching SHA-256 and no
    unlisted file may be uploaded; at most 100 files and 50 GB in total (Zenodo default record limits, 2026-12-01);
  * one draft per package: the deposition id is stored in <dir>/upload_state.json and reused on re-runs, so an
    interrupted upload resumes and files already present with the same MD5 are skipped (no duplicates);
  * each upload is retried with back-off and verified against the MD5 checksum Zenodo returns;
  * --sandbox targets https://sandbox.zenodo.org (test DOIs) for rehearsal.

Usage
  python research_paper/archive/zenodo_upload.py --dir ~/zenodo_v1 --metadata metadata.json            # dry run
  python research_paper/archive/zenodo_upload.py --dir ~/zenodo_v1 --metadata metadata.json --sandbox --execute
  python research_paper/archive/zenodo_upload.py --dir ~/zenodo_v1 --metadata metadata.json --execute
  python research_paper/archive/zenodo_upload.py --dir ~/zenodo_v1 --metadata metadata.json --execute \
      --publish --confirm-publish <deposition id>
metadata.json holds the Zenodo "metadata" object (see ARCHIVE_METADATA.md); it must not contain credentials.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

MAX_FILES, MAX_BYTES = 100, 50 * 10 ** 9
HOSTS = {False: 'https://zenodo.org', True: 'https://sandbox.zenodo.org'}


def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def check_package(d, only):
    sums = d / 'ARCHIVE_SHA256SUMS'
    if not sums.exists():
        sys.exit(f'{sums} missing: build the package first (UPLOAD_CHECKLIST.md)')
    listed = {}
    for line in sums.read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            h, name = line.split(maxsplit=1)
            listed[name.lstrip('*')] = h
    extra = ['ARCHIVE_SHA256SUMS'] + [p.name for p in d.iterdir() if p.is_file() and p.suffix in {'.md', '.cff', '.csv'}
                                      or p.name in {'LICENSE', 'SHA256SUMS'}]
    files = sorted(set(listed) | set(extra))
    if only:
        files = [f for f in files if f in set(only)]
    total = 0
    for name in files:
        p = d / name
        if not p.is_file():
            sys.exit(f'listed file missing: {p}')
        if name in listed:
            actual = digest(p, 'sha256')
            if actual != listed[name]:
                sys.exit(f'SHA-256 mismatch for {name}: {actual} != {listed[name]}')
        total += p.stat().st_size
    if len(files) > MAX_FILES or total > MAX_BYTES:
        sys.exit(f'{len(files)} files, {total / 1e9:.2f} GB exceed the Zenodo record limits (100 files, 50 GB)')
    print(f'package OK: {len(files)} files, {total / 1e9:.2f} GB')
    return files


def session(token):
    import requests  # imported here so that a dry run needs no third-party package
    s = requests.Session()
    s.headers['Authorization'] = f'Bearer {token}'
    return s


def call(s, method, url, ok=(200, 201, 202), retries=5, **kw):
    for attempt in range(retries):
        try:
            r = s.request(method, url, timeout=600, **kw)
            if r.status_code in ok:
                return r
            if r.status_code < 500 and r.status_code != 429:
                sys.exit(f'{method} {url} -> {r.status_code}: {r.text[:300]}')
        except Exception as e:  # network error: retry
            print(f'  retry after error: {type(e).__name__}')
        time.sleep(min(60, 5 * 2 ** attempt))
    sys.exit(f'{method} {url} failed after {retries} attempts')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True, type=Path)
    ap.add_argument('--metadata', required=True, type=Path)
    ap.add_argument('--sandbox', action='store_true')
    ap.add_argument('--only', nargs='*', help='upload only these file names (rehearsal)')
    ap.add_argument('--execute', action='store_true', help='actually contact Zenodo (default: dry run)')
    ap.add_argument('--publish', action='store_true')
    ap.add_argument('--confirm-publish', help='deposition id that you intend to publish')
    a = ap.parse_args()
    d = a.dir.expanduser().resolve()
    files = check_package(d, a.only)
    meta = json.loads(a.metadata.read_text(encoding='utf-8'))
    for key in ('title', 'upload_type', 'description', 'creators', 'access_right'):
        if key not in meta:
            sys.exit(f'metadata.json lacks {key}')
    if 'doi' in meta:
        sys.exit('do not set a DOI by hand; Zenodo reserves it (prereserve_doi)')
    if not a.execute:
        print('dry run: nothing sent. Re-run with --execute to create or resume the draft.')
        return
    token = os.environ.get('ZENODO_TOKEN')
    if not token:
        sys.exit('set ZENODO_TOKEN in the environment')
    base = HOSTS[a.sandbox] + '/api/deposit/depositions'
    s = session(token)
    state_file = d / ('upload_state_sandbox.json' if a.sandbox else 'upload_state.json')
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    if state.get('id'):
        dep = call(s, 'GET', f"{base}/{state['id']}").json()
        print(f"resuming draft {dep['id']}")
    else:
        dep = call(s, 'POST', base, json={'metadata': {**meta, 'prereserve_doi': True}}).json()
        state = {'id': dep['id']}
        state_file.write_text(json.dumps(state))
        print(f"created draft {dep['id']}")
    if dep.get('submitted'):
        sys.exit('this deposition is already published; create a new version instead of uploading again')
    call(s, 'PUT', f"{base}/{dep['id']}", json={'metadata': {**meta, 'prereserve_doi': True}})
    present = {f['filename']: f['checksum'] for f in call(s, 'GET', f"{base}/{dep['id']}/files").json()}
    bucket = dep['links']['bucket']
    for name in files:
        p = d / name
        md5 = digest(p, 'md5')
        if present.get(name, '').replace('md5:', '') == md5:
            print(f'  skip {name} (already uploaded, checksum matches)')
            continue
        size = p.stat().st_size
        print(f'  upload {name} ({size / 1e9:.2f} GB)')
        with open(p, 'rb') as fh:
            r = call(s, 'PUT', f'{bucket}/{name}', data=fh)
        got = r.json().get('checksum', '').replace('md5:', '')
        if got != md5 or r.json().get('size') != size:
            sys.exit(f'verification failed for {name}: server md5 {got}, size {r.json().get("size")}')
    dep = call(s, 'GET', f"{base}/{dep['id']}").json()
    doi = dep.get('metadata', {}).get('prereserve_doi', {}).get('doi')
    print(f"draft {dep['id']} complete; reserved DOI (not yet registered): {doi}")
    print(f"review it at {dep['links'].get('html')}")
    if not a.publish:
        return
    if str(a.confirm_publish) != str(dep['id']):
        sys.exit('--confirm-publish must equal the draft id; nothing published')
    if input(f"Type PUBLISH to make deposition {dep['id']} public permanently: ") != 'PUBLISH':
        sys.exit('not published')
    call(s, 'POST', f"{base}/{dep['id']}/actions/publish")
    print('published; now download and verify the files from another machine (UPLOAD_CHECKLIST.md, step F)')


if __name__ == '__main__':
    main()
