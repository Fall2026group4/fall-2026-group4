# Step 2: verify the downloaded checkpoints

Run these in `~/sae_checkpoints/sae_release` on the Capstone instance.

## 2.1 Archives (required; the download script already ran this)
```bash
sha256sum -c --ignore-missing SHA256SUMS_archives.txt
```
You need **11 lines ending in `OK`** and no `FAILED`. `--ignore-missing` skips the 10 held-back archives that
are listed but not shared.

## 2.2 Every checkpoint (recommended; needs about 20 GB more space)
```bash
for f in gpt2-small_*.tar; do tar -xf "$f"; done        # creates results/... exactly as in the repository
sha256sum -c --ignore-missing SHA256SUMS_checkpoints.txt | grep -c ': OK$'   # must print 512
sha256sum -c --ignore-missing SHA256SUMS_checkpoints.txt | grep -v ': OK$'   # must print nothing
```
You can then delete the extracted `results/` folder; Zenodo receives the `.tar` archives.

## 2.3 Load test (optional)
Use the repository's Python environment:
```bash
python - <<'PY'
import sys; sys.path.insert(0, "sae_loading")
import torch
from load_sae import load_sae
sae = load_sae("results/openwebtext/r2_scaled_saes/checkpoints/layer_8/topk_seed1042/checkpoint_final.pt")
rec, z, _ = sae(torch.randn(4, 768))
print(type(sae).__name__, "latents:", z.shape[-1], "OK")
PY
```
Loading notes are in `README.md` inside the download: safe `weights_only` loading; the 3 historical pilot files need `trusted=True`.

## Reference numbers
* 11 archives, 19,592,885,823 bytes in total including the metadata files; 512 checkpoints.
* Archive hashes: `SHA256SUMS_archives.txt` (in this folder, and identical in the download).
* Checkpoint hashes: `SHA256SUMS_checkpoints.txt`, identical to `docs/checkpoint_registry.csv`.
