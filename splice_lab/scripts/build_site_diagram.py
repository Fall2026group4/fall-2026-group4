"""Copy the research architecture diagram into the site, recoloured for the dark page. Geometry, labels and maths
are untouched: only the default (black) fill of backgrounds and boxes and the pure white of lines/text change.

Source (not modified): architecture/diagrams/sae_faithfulness_architecture.svg, the SVG export of
architecture/diagrams/sae_faithfulness_architecture.drawio (both written by build_sae_architecture.py).
Run from the repository root: python splice_lab/scripts/build_site_diagram.py
"""
import hashlib
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / 'architecture/diagrams/sae_faithfulness_architecture.svg'
OUT = REPO / 'splice_lab/frontend/src/assets/architecture.svg'
SURFACE, INK = '#121216', '#e4e4e8'          # tailwind tokens s1 (surface) and a soft off-white

svg = SRC.read_text()
src_sha = hashlib.sha256(SRC.read_bytes()).hexdigest()
n_white = svg.count('#ffffff')
assert n_white > 0 and '#000000' not in svg
svg = svg.replace('#ffffff', INK)
# Patch paths without a fill (page background, boxes, encoder/decoder, inactive latent cells) default to black;
# inline fills (white active cells, fill: none) take precedence over this rule.
style = (f'<style>g[id^="patch"] > path {{ fill: {SURFACE}; }}</style>')
svg, n = re.subn(r'(<svg\b[^>]*>)', lambda m: m.group(1) + f'\n<!-- source {SRC.relative_to(REPO)} sha256 {src_sha} -->\n' + style, svg, count=1)
assert n == 1
# Scale with the container instead of a fixed point size.
svg = re.sub(r'<svg\b([^>]*?)\swidth="[^"]+"\s+height="[^"]+"', r'<svg\1', svg, count=1)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(svg)
print(f'wrote {OUT.relative_to(REPO)} from {SRC.name} (sha256 {src_sha[:12]}…, {n_white} white fills/strokes recoloured)')
