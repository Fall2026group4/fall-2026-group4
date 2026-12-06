# SAE Faithfulness playground: run, verify, rebuild

A single-page playground (React + Vite + Tailwind, dark theme). The visitor types any prompt; GPT-2 Small or Gemma-2-2B
predicts the next token **without** and **with** the SAE reconstruction spliced in. The page shows the top five tokens on
each side, a probability comparison and five per-input metrics. Every result is computed live for the submitted text.
Progress, decisions and deviations are in `splice_lab/PROGRESS.md`.

```
splice_lab/
  backend/   live.py (inference), server.py (FastAPI), service.py (verified GPT-2 splicing, gates G1–G17), tests
  scripts/   verify_live.py (gates L1–L8), build_demo_data.py (verified recordings), run_*.sh, start_tmux.sh
  data/      live_verification.json, demo_gpt2.json / demo_gemma.json (recordings + held-out references), catalog
  frontend/  the page; e2e/e2e.mjs browser test against the running API
```

## Run

```bash
~/sae-project/splice-lab/splice_lab/scripts/start_tmux.sh
```

This starts tmux session `sae-demo` with window `api` (the models plus FastAPI on 127.0.0.1:8000) and window `site`
(Vite on 127.0.0.1:5173, which proxies `/api`). Both models load in about 20 s; the page shows "Loading …" until then.

To view it from a laptop, forward port 5173: use the VS Code Ports panel, or run
`ssh -N -L 5173:127.0.0.1:5173 <user>@<ec2-host>`. Then open http://localhost:5173.

tmux does not survive a reboot. To start the playground automatically, add this entry once:
`(crontab -l 2>/dev/null; echo '@reboot $HOME/sae-project/splice-lab/splice_lab/scripts/start_tmux.sh >> $HOME/sae-project/splice-lab/splice_lab/logs/start_tmux.log 2>&1') | crontab -`

## Configurations (fixed in `backend/live.py`, not selectable)

| | GPT-2 Small | Gemma-2-2B |
|---|---|---|
| Site | `blocks.8.hook_resid_pre` (TransformerLens) | layer-12 `resid_post` (output of `model.layers[12]`) |
| SAE | in-house TopK `L8/base/topk/s42`, 3,072 features, k = 128; checkpoint SHA-256 = `catalog.json` | Gemma Scope `layer_12/width_16k/average_l0_82` (the M6 SAE); `params.npz` SHA-256 = M6 gates V5 |
| Code | research `Splicer` + `sae_fn` | M6 `JumpReLUSAE` + `LayerSplice`, pinned revisions, strict determinism |
| Precision | float32 | **float32**, TF32 off (M6 used bf16; see below) |
| Prompt limit | 127 tokens (SAE training context) | 1,023 tokens (M6 context) |
| Held-out line | top-1 agreement 0.782, 12,600 OWT validation predictions | 0.857, 253,632 Pile validation predictions (M6, bf16) |

**Every request:**
* The text is tokenised once (BOS + text, with trailing whitespace removed). The original, SAE and identity passes all
  use that token tensor.
* The SAE replaces every non-BOS position.
* The identity pass must reproduce the original output, otherwise the request fails.
* Over-limit input is refused, never truncated.

**Metrics,** all at the final position, the one displayed:
* **Prediction:** whether the top token is the same.
* **Confidence change:** p_with(original top token) − p_without, in percentage points.
* **KL divergence:** KL(without ‖ with) over the full vocabulary, in nats (float64 from the float32 log-softmax).
* **Recon. cosine:** cos(x, x̂) for the activation at the last token.
* **Recon. error:** ‖x − x̂‖² / ‖x‖² for the same activation.

The earlier KL inconsistency, where the headline used teacher-forced positions 1..T−2 while the bars showed the final
position, cannot recur: the KL shown is the KL of the distribution shown.

## Verification (`scripts/verify_live.py` → `data/live_verification.json`)

`/api/predict` answers 503 unless this report passed for exactly the running code (`live.live_code_hash()`, which covers
`live.py`, `service.py` and the research modules). GPT-2 also requires the G1–G17 report.

| Gate | Result (2026-12-06, A10G) |
|---|---|
| L1 checkpoint identities | pass |
| L2 live = verified recordings, 16 prompts × 2 | GPT-2 max \|dp\| 6e-8. Gemma: float32 live vs bf16 recordings, same top tokens on all, \|dp\| ≤ 0.026 |
| L3 independent recomputation, 12 arbitrary prompts | all within 1e-4 (GPT-2: HF + hand-written SAE; Gemma: layer-13 pre-hook + hand-written JumpReLU) |
| L4 intervention positions | BOS unchanged; every other position equals the SAE output |
| L5 repeated requests | bit-identical |
| L6 input handling | empty, whitespace-only and over-limit input refused; trailing whitespace handled identically |
| L7 latency and memory | GPT-2 about 83 ms; Gemma 108–173 ms (676 ms at 1,023 tokens). 10.7 GB resident, 14.1 GB peak |
| L8 float32 research reproduction | the R3 fp32 reference (8 Pile documents) is reproduced to 1.2e-6 relative, top-1 exact |

**Precision.** In bf16, the M6 setting, Gemma's logits produced exact ties, and the top token differed from float32 on 2
of 12 arbitrary prompts. That report is kept as `data/live_verification_bf16_superseded.json`. The playground therefore
serves Gemma in float32. The held-out line is M6's bf16 result; R3 found bf16 within ±0.005 of fp32 on ΔCE and KL.

## Tests and rebuild

```bash
source splice_lab/.env; export SPLICE_LAB_ARTIFACT_ROOT
$SPLICE_LAB_VENV/bin/python -m pytest -q splice_lab/backend/tests          # 12 tests
$SPLICE_LAB_VENV/bin/python splice_lab/scripts/verify_live.py              # API stopped; refuses to overwrite the report
cd splice_lab/frontend && npx vitest run && node e2e/e2e.mjs http://127.0.0.1:5173 ../screenshots   # 8 + 17 checks
```

After any change to `live.py` or the research code, move the old report aside and run `verify_live.py` again; until then
the API refuses to predict. The research-explanation PDF (`pdf/`) is unaffected.
