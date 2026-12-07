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
| 2 | User: `modal token new`; $30 free credit plus $20 spend limit (user-confirmed; not readable via CLI or SDK) | DONE |
| 3 | Stage and upload assets: 22 files, 10.6 GiB; SAE hashes checked; volume names and sizes equal to staging | DONE |
| 4 | Deploy. GPU endpoint behind a Modal proxy token (edge 401, no container start) plus the shared secret. Cold start to both models ready about 26 s | DONE (visitor-IP check: step 6) |
| 5 | Verify inference parity on Modal against the local verification reports | pending |
| 6 | External browser test: both models, custom prompts, paragraph generation, metrics, loading and errors, rate limits | pending |
| 7 | Docs (maintain, restart, shut down), push branch, PR (not merged) | pending |

## Issues found and fixed during deployment

1. **The secret step needed `python-dotenv`.** The failed run left a temporary secret file behind; it was deleted
   unused. `deploy.sh` now removes the file on any exit.
2. **The web function crash-looped** because `REPO = HERE.parents[2]` fails inside the container. The path is now
   resolved only when `modal.is_local()`. No GPU time was used.
3. **The secret-existence check missed the secret** because the CLI table truncates names; it now reads the JSON
   output.
4. **The GPU endpoint could be woken by unauthenticated requests:** the app refused them with 404, but only after a
   container had started. It now uses `requires_proxy_auth=True`, so Modal's edge refuses them with 401 in about
   25 ms and no container starts.
5. **The proxy token was refused,** for two reasons:
   * the wrong JSON field was read;
   * new tokens are scoped and must be allowed on the environment.

   Both are fixed in `create_edge_token.py`, which reads the named fields and runs `proxy-tokens allow ... main`.
6. **HTTP 422 on POST routes:** `from __future__ import annotations` hid the `Request` type from FastAPI. Removed.
