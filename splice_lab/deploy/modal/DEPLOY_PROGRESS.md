# Public deployment on Modal: progress tracker

Branch `deploy/modal`, from `demo/paragraph-gen` at `c1157ca`. PR into `main`, not merged.

## Decision (2026-12-07, user-approved)

* **Platform:** Modal, serverless GPU (A10G).
* **Budget:** $30 free monthly credit plus a $20 spend limit, both set by the user in the dashboard. That is at
  most $20/month out of pocket. The limit is user-confirmed: the Modal CLI and SDK cannot read it.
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
| 5 | Parity with the local EC2 backend: 16/16 requests within 1e-5. 12 predictions (6 prompts × 2 models, including Unicode) and 4 generations (greedy 64, seeded sampling 128, both models). 1,933 numbers, max abs diff 2.0e-6; all tokens and texts identical. `verification/parity_report.json` | DONE |
| 6 | Browser (headless Chrome, public URL; `E2E_PACE=1`): 32/32 checks, `verification/e2e_public_url.json`. Further checks are listed below | DONE |
| 7 | Docs (`README.md`, `splice_lab/README.md`). Pre-push scan of all commits: no weights, secrets, token values, home paths or restricted artifacts. Branch pushed and PR opened into `main`, not merged (user-approved 2026-12-07) | DONE |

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

## Further verification (2026-12-07)

* **Security:**
  * The GPU URL without the token returns 401 at Modal's edge; no container starts.
  * `/docs`, `/openapi.json`, unknown `/api/*` routes and path traversal return 404.
  * CSP, X-Frame-Options DENY, nosniff, no-referrer and Permissions-Policy are on every page.
  * `robots.txt` disallows `/api/`.
* **Rate limits:**
  * The 21st prediction within a minute gets 429 with Retry-After.
  * A fake `X-Forwarded-For` does not reset the limit, because the visitor IP is the entry Modal's edge appends.
  * Of 3 concurrent 256-token Gemma paragraphs, 2 ran and the 3rd got 429 with a message.
* **Input errors:** empty prompt, more than 4,000 characters, more than 127 GPT-2 tokens, invalid model, malformed
  JSON and invalid decoding settings each return 422 with a message. A body over 32 KB returns 413.
* **Cold start:** both models ready about 26 s after the first health poll. Health is answered from the cache
  ('loading') while the container starts, so the page shows its loading state.
* **Latency, warm:**
  * prediction 0.25–0.75 s;
  * Gemma decoding about 59 ms/token, so 256 tokens take about 30 s;
  * GPT-2, 128 tokens: about 9.5 s.
* **Scale to zero:** 0 containers about 7 minutes after the last request.
* **Independence from EC2:** the site and `modal_app.py` contain no localhost, EC2 or AWS references. Everything is
  served from Modal.
* **Cost of deployment and testing:** $0.46 (`modal billing report --for today`, 2026-12-07).
* **Tests:**
  * backend 41/41;
  * frontend vitest 16/16;
  * `src/tests`: 289 passed and 8 failed. The same failures occur on the base commit `c1157ca`, and no research code
    was changed.

## Optimisation decisions

* The GPU stays at zero when idle (`min_containers=0`); a warm container would cost about $850/month.
* The scale-down window is 5 minutes. This avoids a second cold start within a visit and costs about $0.10 per visit.
* A CPU proxy serves the page and answers health from the cache while the GPU starts, so crawlers and page loads never
  wake the GPU.
* One GPU container at most (`max_containers=1`): this caps cost, and the backend already serialises inference.
* Weights stay in fp32, as on EC2 and as verified. bf16 or a smaller GPU would change the numbers, so it was not done.
