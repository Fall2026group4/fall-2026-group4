# Public deployment on Modal: progress tracker

Branch `deploy/modal`, from `demo/paragraph-gen` at `c1157ca`. PR into `main`, not merged.

## Decision (2026-12-07, user-approved)

* **Platform:** Modal, serverless GPU (A10G).
* **Budget:** $30/month, Modal's free monthly credit. It is enforced by the Modal workspace budget (Usage & Billing),
  which the user sets.
* **Rejected:**
  * EC2 + Tailscale Funnel: tied to the capstone instance staying on, and the user would have to install packages.
  * Hugging Face Space: needs billing, $1.00/h while awake, and slower wake-up.

## Architecture

```
browser ──HTTPS──> web (Modal CPU, 0.25 core; scales to zero)
                   ├─ serves splice_lab/frontend/dist (byte-identical to the build served on EC2)
                   └─ /api/* ──HTTPS + shared secret──> gpu (Modal A10G; ≤ 1 container; stops 5 min after last request)
                                                        └─ unchanged FastAPI backend, public mode (rate limits)
private volume sae-faithfulness-demo-assets: 3 cleared GPT-2 SAEs, GPT-2, Gemma-2-2B @c5ebcd4, Gemma Scope L12 params
```

**Code changes:**
* `backend/public.py`: opt-in trusted visitor header (`SPLICE_LAB_VISITOR_HEADER`), plus a test. It is unset
  everywhere except the Modal GPU function.
* Everything else is new, in `deploy/modal/`.

**Not deployed:**
* any GoT or RepE checkpoint;
* activation caches, datasets and other research files. Only 13 research files are shipped (`modal_app.py`,
  `RESEARCH_FILES`).

## Steps

| # | Step | Status |
|---|---|---|
| 1 | Branch, Modal app, staging and deploy scripts, visitor-header test | DONE (checkpoint commit) |
| 2 | User: `modal token new`, and workspace budget $30 | waiting for user |
| 3 | Stage and upload assets (hash-checked) | pending |
| 4 | Deploy; check the proxy secret, the trusted visitor IP and the cold-start loading state | pending |
| 5 | Verify inference parity on Modal against the local verification reports | pending |
| 6 | External browser test: both models, custom prompts, paragraph generation, metrics, loading and errors, rate limits | pending |
| 7 | Docs (maintain, restart, shut down), push branch, PR (not merged) | pending |
