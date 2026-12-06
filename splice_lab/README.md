# SAE Faithfulness demo: build, run, verify

A single static page (React + Vite + Tailwind, dark theme) with two tabs, GPT-2 Small and Gemma-2-2B. For 16 fixed
prompts it shows the five most likely next tokens **without** and **with** the SAE, and the probability change of every
token in either list. It has no backend and no live inference. The page imports two verified data files at build time.
Progress and decisions are in `splice_lab/PROGRESS.md`.

## Configurations (fixed in `scripts/build_demo_data.py`, not selectable on the page)

| | GPT-2 Small | Gemma-2-2B |
|---|---|---|
| Site | `blocks.8.hook_resid_pre` | layer-12 `resid_post` (output of `model.layers[12]`), bf16 |
| SAE | in-house TopK `L8/base/topk/s42`, 3,072 features, k = 128 | Gemma Scope `layer_12/width_16k/average_l0_82` (the M6 SAE) |
| Identity | checkpoint SHA-256 = `catalog.json` | `params.npz` SHA-256 = M6 `gates.json` V5; model and SAE at M6's pinned revisions |
| Replaced positions | every non-BOS position | every non-BOS position |
| Held-out line on the page | top-1 agreement 0.7817 on 12,600 OWT validation predictions (`results/openwebtext/spliced_evaluation/per_run.csv`) | 0.8567 on 253,632 Pile predictions (M6 `summary_by_layer.csv`, validation) |
| Output | `data/demo_gpt2.json` | `data/demo_gemma.json` |

## Verification (the build stops on any failure)

**GPT-2:**
* The research path is `backend/service.py`. The build runs only if `verification_report.json` (gates G1–G17)
  matches the code hash.
* An independent recomputation uses HF GPT-2, a hand-written SAE forward pass and fp64 softmax. It must agree within
  1e-4 on every shown probability and on the final-position KL.
* The identity control must be exactly 0.
* Result: max |dp| 7.2e-6.

**Gemma:**
* The research path is the M6 code (`pile_splicing.JumpReLUSAE` and `LayerSplice`, strict determinism).
* The hook output must equal `hidden_states[13]`, and the identity splice must leave the logits bit-identical.
* **Reproduction gate:** the first 64 evaluation documents of the M6 Pile sample are recomputed, with token hashes
  checked. Using R3's precision test (mean paired per-prediction difference, 95 % bootstrap CI inside ±0.005), the
  build must be equivalent to M6 (T4) on ΔCE, KL and top-1, and to the R3 fp32 reference on ΔCE and KL.
* Top-1 against fp32 is +0.003 with CI upper 0.0058. It is descriptive only, as M6's own run was also beyond the
  margin in R3 Q0b. The deviation is recorded in `PROGRESS.md`.
* An independent path (pre-hook on layer 13 plus a hand-written JumpReLU from the raw npz) must agree within 1e-3.
  Result: max |dp| 6e-8.
* An **fp32 recomputation** must give the same top token without and with the SAE for all 16 prompts. Result: max
  |p_bf16 − p_fp32| 0.026.

The prompts were written before the run, are the same for both models, and every result is shown: GPT-2 9 same,
7 changed; Gemma 15 same, 1 changed. They are an illustration; the held-out line is the evidence. No test split is read.

## Run

```bash
~/sae-project/splice-lab/splice_lab/scripts/start_tmux.sh     # tmux session sae-demo, serves 127.0.0.1:5173
```

To view it from a laptop, forward port 5173: use the VS Code Ports panel, or run
`ssh -N -L 5173:127.0.0.1:5173 <user>@<ec2-host>`. Then open http://localhost:5173.

tmux does not survive a reboot. To start the demo automatically, add this entry once:
`(crontab -l 2>/dev/null; echo '@reboot $HOME/sae-project/splice-lab/splice_lab/scripts/start_tmux.sh >> $HOME/sae-project/splice-lab/splice_lab/logs/start_tmux.log 2>&1') | crontab -`

## Rebuild and test

```bash
source splice_lab/.env; export SPLICE_LAB_ARTIFACT_ROOT
$SPLICE_LAB_VENV/bin/python splice_lab/scripts/build_demo_data.py         # CUDA, about 8 min; refuses to overwrite
$SPLICE_LAB_VENV/bin/python -m pytest -q splice_lab/backend/tests         # 10 tests, incl. data provenance
cd splice_lab/frontend && npx vitest run && node e2e/e2e.mjs http://127.0.0.1:5173 ../screenshots   # 9 + 12 checks
```

The research-explanation PDF (`pdf/`) is rebuilt with `build_pdf.py` and checked with `check_pdf_numbers.py`.
