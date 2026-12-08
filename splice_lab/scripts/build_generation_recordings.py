"""Recorded paragraph generations for the page's suggested prompts (fallback when live generation is unavailable).

Writes splice_lab/data/generation_recordings.json with the verified code (refuses unless
data/generation_verification.json passed for the current gen_code_hash, and refuses to overwrite).
Every entry is the same payload as the 'done' event of /api/generate. The page labels them "Recorded output (not live)".
Run from the repository root (CUDA), with the API stopped:
    source splice_lab/.env; export SPLICE_LAB_ARTIFACT_ROOT HF_HUB_OFFLINE=1
    $SPLICE_LAB_VENV/bin/python splice_lab/scripts/build_generation_recordings.py
"""
from __future__ import annotations

import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from splice_lab.backend import generation as g  # noqa: E402
from splice_lab.backend import live as lv  # noqa: E402

OUT = lv.REPO / 'splice_lab/data/generation_recordings.json'
APP = lv.REPO / 'splice_lab/frontend/src/App.tsx'


def suggestions():
    """The suggested prompts exactly as the page lists them (single source of truth: App.tsx)."""
    block = re.search(r'const SUGGESTIONS = \[(.*?)\];', APP.read_text(), re.S).group(1)
    return [json.loads('"' + s.replace('"', '\\"') + '"') for s in re.findall(r"'((?:[^'\\]|\\.)*)'", block)]


def main():
    if OUT.exists():
        sys.exit(f'{OUT.relative_to(lv.REPO)} exists; move it aside to rebuild')
    rep = json.loads(g.GEN_REPORT.read_text())
    if not rep.get('passed') or rep.get('gen_code_hash') != g.gen_code_hash():
        sys.exit('generation is not verified for this code; run verify_generation.py first')
    L = lv.Live()
    L.load()
    lock = threading.Lock()
    entries = []
    for key in ('gpt2', 'gemma'):
        m = L.models[key]
        ad = g.ADAPTERS[key](m)
        for text in suggestions():
            for n in g.LENGTHS:
                plan = g.prepare(m, key, text, n)
                ev = list(g.run(ad, plan, lock))
                entries.append({'model': key, 'text': text, 'max_new': n, 'result': g.summary(ad, plan, ev[-1][1], lock)})
                print(key, n, repr(text), {k: v['n_generated'] for k, v in entries[-1]['result']['streams'].items()}, flush=True)
    OUT.write_text(json.dumps({'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                               'gen_code_hash': g.gen_code_hash(), 'verification_utc': rep['generated_utc'],
                               'note': 'Recorded with the verified generation code; shown only when live generation is unavailable.',
                               'entries': entries}, indent=1, ensure_ascii=False) + '\n')
    print(f'wrote {OUT.relative_to(lv.REPO)} ({len(entries)} entries)')


if __name__ == '__main__':
    main()
