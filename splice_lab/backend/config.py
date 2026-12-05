"""Paths and constants for the Splice Lab backend.

The code lives in this repository (any worktree). Checkpoints and activation caches are gitignored research artifacts.
They are read, never written, from ``SPLICE_LAB_ARTIFACT_ROOT``. By default this is the repository root. On the project
server it is the original checkout (see splice_lab/README.md).
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPLICE_LAB = REPO / 'splice_lab'
DATA_DIR = SPLICE_LAB / 'data'
CATALOG_JSON = DATA_DIR / 'catalog.json'
VERIFICATION_REPORT = DATA_DIR / 'verification_report.json'
FALLBACK_DIR = DATA_DIR / 'fallback'


def artifact_root() -> Path:
    root = Path(os.environ.get('SPLICE_LAB_ARTIFACT_ROOT', str(REPO))).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'SPLICE_LAB_ARTIFACT_ROOT={root} is not a directory')
    return root


# Research protocol constants (scripts/shared/spliced_reconstruction_evaluation.py)
MODEL_NAME = 'gpt2-small'
BOS_ID = 50256
VOCAB = 50257
MAX_TOKENS = 128            # including BOS: the GPT-2 SAEs were trained on 128-token contexts (manuscript §5.1, N7)
MIN_TOKENS = 3              # BOS + 2 text tokens: at least one teacher-forced prediction
LAYERS = (1, 3, 8, 11)      # approved four layers (plan §7)
NOISE_SEED = 20261107       # Phase-0 seed base for the norm-matched random-error control
ARCH_ORDER = ('relu', 'topk', 'jumprelu')   # Phase-0 ARCHS order (used in its random-control seed)
