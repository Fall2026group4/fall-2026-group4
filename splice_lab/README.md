# SAE Faithfulness playground: run, verify, rebuild

A single-page playground (React + Vite + Tailwind, dark theme). The visitor types any prompt, and GPT-2 Small or
Gemma-2-2B predicts the next token with each SAE's reconstruction spliced in. There are three panels (**ReLU, TopK and
JumpReLU SAE**), each with its top token and five alternatives, plus a comparison table: top token preserved,
confidence change, KL, cosine, normalized error, L0 and held-out top-1. The original model runs internally as the
reference and has no panel. A **Full paragraph** mode (toggle in the input box; 64 / 128 / 256 new tokens) streams a
continuation (Greedy, or Sampled with the decoding study's preset and a seed) by the original model (shown as the reference) and by each SAE into the same three cards, with
free-running and teacher-forced sequence metrics (see "Paragraph generation" below). Everything is computed live for
the submitted text; a labelled recorded output is shown only if live generation fails. Progress, decisions and deviations are
in `splice_lab/PROGRESS.md`.

```
splice_lab/
  backend/   live.py (inference), generation.py (paragraphs), server.py (FastAPI), service.py (verified GPT-2 splicing, gates G1–G17), tests
  scripts/   verify_live.py (gates L1–L8), build_demo_data.py (verified recordings), run_*.sh, start_tmux.sh
  data/      live_verification.json, demo_gpt2.json / demo_gemma.json (recordings used by gate L2), catalog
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

## Public website (Modal; 2026-12-07)

**https://aditi650--sae-faithfulness-demo.us-east.modal.run**. It does live inference on GPT-2 Small and Gemma-2-2B
and does not depend on EC2, SSH or a laptop.

* **Architecture:**
  * a Modal CPU proxy serves this site unchanged;
  * one A10G runs this backend unchanged, in public mode. It starts on demand and stops 5 minutes after the last
    request. Modal's edge refuses it without a proxy token, which only the proxy has, and the app also checks a shared
    secret.
  * Assets are on a private volume: the 3 cleared GPT-2 L8 SAEs, GPT-2, Gemma-2-2B and Gemma Scope L12.
* **Verified:**
  * parity with the EC2 backend: 16/16 requests within 1e-5, max abs diff 2.0e-6, identical tokens and texts;
  * headless Chrome on the public URL: 32/32;
  * rate limits, input errors, security headers, the direct-GPU refusal, cold start (about 26 s) and scale to zero.
* **Billing safeguards:**
  * at most one GPU, and none while idle;
  * per-visitor and global rate limits;
  * at most 2 concurrent paragraphs;
  * request timeouts and a 32 KB body limit;
  * Modal's $30 credit plus the user's $20 spend limit, so at most $20/month out of pocket.

  Idle cost is about $0.95/month of storage; awake costs about $1.18/hour.
* **Limitations:**
  * the first visit after idle waits about 25 s;
  * Gemma has only the JumpReLU SAE;
  * limits are per IP;
  * the spend limit is set in the Modal dashboard and cannot be read from the CLI.
* **Operations** (redeploy, stop, remove): `deploy/modal/README.md`. Details: `deploy/modal/DEPLOY_PROGRESS.md`.

## Public link (Tailscale Funnel + systemd; 2026-12-07; superseded by Modal above, Funnel never enabled)

The public site runs as one process in **public mode** (`SPLICE_LAB_PUBLIC=1`, `backend/public.py`). The API also serves
the built site (`frontend/dist`) on 127.0.0.1:8000. Tailscale Funnel publishes that port as a fixed HTTPS address
(`https://<machine>.<tailnet>.ts.net`). Nothing listens on a public interface, and no firewall port is opened.

* **Persistence:** systemd unit `splice-lab.service`, installed by `sudo splice_lab/deploy/install_service.sh` from
  the template `deploy/splice-lab.service.in`. It starts at boot and restarts 5 s after a crash. The Funnel
  configuration (`tailscale funnel --bg 8000`) lives in `tailscaled`'s state, so it survives reboots and keeps the
  same URL.
* **Limits per visitor** (last `X-Forwarded-For` entry, which the local proxy appends):
  * `/api/predict`: 20 per minute and 300 per hour;
  * `/api/generate`: 4 per minute and 40 per hour;
  * all visitors together: 120 per minute;
  * at most 2 paragraphs running or queued, otherwise "busy" (429).
  Limits are in memory and reset on restart. `SPLICE_LAB_RATE_SCALE` multiplies them; it exists for the browser test
  suite only.
* **Headers and docs:** CSP `default-src 'self'`, `X-Frame-Options: DENY`, nosniff, no-referrer. `/docs` and
  `/openapi.json` are off.
* **What runs is the checkout in this worktree.** Rebuild the site after any frontend change.

```bash
# after a code or frontend change
cd splice_lab/frontend && npm run build && cd - && sudo systemctl restart splice-lab
systemctl status splice-lab            # state;  journalctl -u splice-lab -f   for the log
tailscale funnel status                # the public URL
sudo systemctl stop splice-lab         # take the site down (the Funnel then answers 502)
tailscale funnel --bg off 8000         # remove the public URL entirely; re-enable with: tailscale funnel --bg 8000
```

The site is reachable only while the EC2 instance runs. Stopping the instance takes it offline, and it comes back by
itself when the instance starts again.

## Configurations (fixed in `backend/live.py`, not selectable)

| | GPT-2 Small | Gemma-2-2B |
|---|---|---|
| Site | `blocks.8.hook_resid_pre` (TransformerLens) | layer-12 `resid_post` (output of `model.layers[12]`) |
| ReLU | in-house `L8/base/relu/s42`, OWT-val L0 134.9, held-out top-1 0.722 | **not available**: no such SAE exists in the project |
| TopK | in-house `L8/base/topk/s42`, L0 128, top-1 0.782 | **not available** |
| JumpReLU | in-house `L8/base/jumprelu/s42`, L0 132.5, top-1 0.779 | Gemma Scope `layer_12/width_16k/average_l0_82` (the M6 SAE); top-1 0.857 (M6, bf16) |
| Comparability | same layer, width 3,072, seed 42, 15k steps; L0 matched within 10 % of 128 (`per_run.csv` `matched_10pct`) | one SAE |
| Identity | checkpoint SHA-256 = `catalog.json` | `params.npz` SHA-256 = M6 gates V5 |
| Code | research `Splicer` + `sae_fn` | M6 `JumpReLUSAE` + `LayerSplice`, pinned revisions, strict determinism |
| Precision | float32 | float32, TF32 off (M6 used bf16; see below) |
| Prompt limit | 127 tokens | 1,023 tokens |

**Every request:**
* One tokenisation (BOS + text, trailing whitespace removed) is shared by all passes: original, identity (must
  reproduce the original), and one spliced pass per SAE.
* Every non-BOS position is replaced.
* Over-limit input is refused, never truncated.

**Metrics.**
* At the final position (the prediction shown):
  * **KL(original ‖ SAE)** over the full vocabulary, in nats;
  * **top token preserved**;
  * **confidence change** = p_SAE − p_original of the original top token, in percentage points.
* Over all replaced tokens of the prompt (`faithfulness_metrics.reconstruction_metrics`):
  * **cosine** (mean);
  * **normalized error** = `relative_sq_error`, ‖x − x̂‖² / ‖x‖²;
  * **L0** (mean active features).
* The research `nmse` divides by the variance around a dataset mean, which one prompt cannot estimate, so it is not
  used per prompt.

## Verification (`scripts/verify_live.py` → `data/live_verification.json`)

`/api/predict` answers 503 unless this report passed for exactly the running code (`live.live_code_hash()`, which covers
`live.py`, `service.py` and the research modules). GPT-2 also requires the G1–G17 report.

| Gate | Result (2026-12-06, A10G) |
|---|---|
| L1 identities and comparability | all 4 SAEs; GPT-2 same layer, width, seed and method, L0 matched; Gemma ReLU and TopK unavailable |
| L2 live = verified computation | each GPT-2 SAE equals `SpliceService.splice` (≤ 1.3e-7); TopK and Gemma equal the recordings (Gemma fp32 vs bf16 recordings: same top tokens, \|dp\| ≤ 0.03) |
| L3 independent recomputation, 12 arbitrary prompts | HF GPT-2 + hand-written ReLU, TopK and JumpReLU; Gemma layer-13 pre-hook + hand-written JumpReLU. Every metric ≤ 6e-5; L0 exact |
| L4 intervention positions | per SAE: BOS unchanged, every other position equals that SAE's output |
| L5 repeated requests | bit-identical |
| L6 input handling | empty, whitespace-only and over-limit input refused; trailing whitespace handled identically |
| L7 latency and memory | GPT-2 (3 SAEs) about 130 ms; Gemma 109–175 ms (0.7 s at 1,023 tokens). 10.7 GB resident, 14.5 GB peak |
| L8 float32 research reproduction | the R3 fp32 reference (8 Pile documents) is reproduced to 1.2e-6 relative, top-1 exact |

**Precision.** In bf16, the M6 setting, Gemma's logits produced exact ties, and the top token differed from float32 on 2
of 12 arbitrary prompts. That report is kept as `data/live_verification_bf16_superseded.json`; the single-SAE report is `live_verification_v1_superseded.json`. The playground therefore
serves Gemma in float32. The held-out line is M6's bf16 result; R3 found bf16 within ±0.005 of fp32 on ΔCE and KL.

## Paragraph generation (`backend/generation.py`, `POST /api/generate`)

Continuation (64, 128 or 256 new tokens) by the original model and by each available SAE, streamed as
server-sent events (`start`, one `step` per position with text deltas, `done`, `error`). Same prompt tokens and
decoding for every stream; the SAE replaces every non-BOS position, prompt and generated tokens alike, under a
per-stream KV cache. Context limits include the generated tokens: GPT-2 127 (so at most 127 − prompt tokens are
generated, reported as "context limit"), Gemma 1023.

| Metric group | Metrics | Meaning |
|---|---|---|
| Free-running | identical prefix, tokens generated, stop reason, repeated 4-grams | each model continues its own text; descriptive only |
| Teacher-forced on the original continuation | KL, top-1 agreement, NLL increase (nats/token), cosine, normalized error, L0 | every model sees the same prefixes (one uncached pass) |

Paragraphs are qualitative: they are not evidence of truth-information or causal preservation.

**Decoding** (`Decoding` in `generation.py`; request field `decoding`). Greedy (deterministic, for comparisons) or
sampled with temperature / top-k / top-p and an optional repetition penalty, processed in the Hugging Face order and
identical for every stream; one seeded uniform per step is shared by all streams (same seed → same output). The page
offers Greedy and Sampled = **top-p 0.9, temperature 0.7**, chosen by the pre-registered decoding study
(`scripts/decoding_study.py` → `data/decoding_study.json`, `data/decoding_presets.json`; PROGRESS.md "Decoding
study"). Repetition and factual errors are mostly greedy decoding and the models themselves (the original model too).
Gates R0-R6 (`scripts/verify_decoding.py` → `data/decoding_verification.json`; run 1 kept as
`decoding_verification_v1_failed.json`, Deviation 2): greedy unchanged; original greedy and greedy + penalty = HF
`generate` token for token (16/16 each); processed distributions = HF processors; sampling reproducible and
seed-dependent; GPT-2 penalty on HF-scale logits (TransformerLens centres them). `/api/generate` needs both reports.

**Verification** (`scripts/verify_generation.py` → `data/generation_verification.json`, re-run for the decoding code
and passed; earlier reports kept: run 1 `generation_verification_v1_failed.json` (Deviation 1), run 2
`generation_verification_v2.json`, `generation_verification_v3_superseded.json`). `/api/generate` answers 503 unless the report
passed for `gen_code_hash()`.

| Gate | Result |
|---|---|
| G1 first token and prefill = next-token pipeline | 32/32; max \|Δ log p\| GPT-2 0.0, Gemma 7.6e-5 |
| G2 KV-cached = uncached (full recompute every step) | 32/32 streams, 4,491 tokens, 0 divergences; GPT-2 TopK log-prob gap (5.4e-3) only at steps with a TopK feature-set near-tie (Deviation 1) |
| G3 identity stream = original | passed |
| G4 replaced positions (prefill 1..n−1, each new position; BOS never) | passed |
| G5 context limits, budgets, stop rules, refusals | passed |
| G6 teacher-forced metrics vs independent code; first position = next-token KL | max diff 1.1e-6 (GPT-2), 1.3e-7 (Gemma) |
| G7 repeatability | bit-identical |
| G8 latency (A10G, warm), 256 requested | GPT-2 4 streams × 122 tokens 10.4 s (84 ms/step); Gemma 2 streams × 256 tokens 15.4 s (60–73 ms/step); +0.3 / +1.5 GB peak; 27/27 runs completed |

**Tests:** vitest 16/16, backend 32/32, browser 32/32 (`e2e/e2e.mjs`, paragraph and decoding checks included).

**Fallback:** `scripts/build_generation_recordings.py` → `data/generation_recordings.json` (5 suggested prompts × 3
lengths × 2 models, recorded with the verified code). The page shows them only when live generation is unavailable,
labelled "Recorded output (not live, greedy)"; greedy outputs are unchanged by the decoding work (gate R0).

## Tests and rebuild

```bash
source splice_lab/.env; export SPLICE_LAB_ARTIFACT_ROOT
$SPLICE_LAB_VENV/bin/python -m pytest -q splice_lab/backend/tests          # 40 tests
$SPLICE_LAB_VENV/bin/python splice_lab/scripts/verify_live.py              # API stopped; refuses to overwrite the report
cd splice_lab/frontend && npx vitest run && node e2e/e2e.mjs http://127.0.0.1:5173 ../screenshots   # 16 + 32 checks
# against the public-mode service instead: restart it with SPLICE_LAB_RATE_SCALE=50, then e2e.mjs http://127.0.0.1:8000
```

After any change to `live.py` or the research code, move the old report aside and run `verify_live.py` again; until then
the API refuses to predict. The research-explanation PDF (`pdf/`) is unaffected.
