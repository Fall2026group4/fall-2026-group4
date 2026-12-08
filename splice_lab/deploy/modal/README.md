# Public deployment on Modal

**URL:** https://aditi650--sae-faithfulness-demo.us-east.modal.run

It runs only on Modal: no EC2 instance, SSH tunnel or laptop is involved. Design, verification and history:
`DEPLOY_PROGRESS.md`.

## How it works

* **`web`** (CPU, 0.25 core):
  * serves the unchanged built site;
  * forwards `/api/*` to `gpu`.
* **`gpu`** (one A10G at most):
  * runs the unchanged FastAPI backend in public mode;
  * stops 5 minutes after the last request.
* **Locks on `gpu`.** It can be called only by `web`:
  * Modal's edge requires a workspace proxy token, so requests without it get 401 and never start a container;
  * the app also requires a shared secret.
* **Assets:** the private volume `sae-faithfulness-demo-assets` (10.6 GiB). It holds:
  * the 3 cleared GPT-2 L8 SAEs;
  * GPT-2;
  * Gemma-2-2B;
  * the Gemma Scope L12 parameters.

## Cost

Measured rates (`modal billing rates`):
* GPU container about $1.18/hour, only while awake;
* web container about $0.016/hour, only while awake;
* storage about $0.95/month.

Idle cost is storage only. A visit wakes the GPU for at least 5 minutes, about $0.10.

Cap: $30 free monthly credit plus a $20 spend limit, both set by the user in the Modal dashboard. The most that can be
billed is $20/month, at about 42 GPU-hours. The credit alone covers about 25 GPU-hours.

Spend so far: `modal billing report --for "this month"`.

## Operate

All commands are run from the repository root, with `MODAL=~/sae-project/modal-venv/bin/modal`.

| Task | Command |
|---|---|
| Status, containers | `$MODAL app list`; `$MODAL container list` |
| Logs | `$MODAL app logs sae-faithfulness-demo` |
| Redeploy (after code or site changes; rebuild `frontend/dist` first) | `bash splice_lab/deploy/modal/deploy.sh` |
| **Stop the site** (URL returns 404; no compute charges; volume and secrets kept) | `$MODAL app stop sae-faithfulness-demo` |
| Restart after a stop | `bash splice_lab/deploy/modal/deploy.sh` |
| Remove everything (also ends the storage charge) | stop the app, then `$MODAL volume delete sae-faithfulness-demo-assets`, `$MODAL secret delete sae-faithfulness-demo-proxy`, `$MODAL secret delete sae-faithfulness-demo-edge`, `$MODAL dict delete sae-faithfulness-demo-health`, `$MODAL workspace proxy-tokens delete <wk-id from proxy-tokens list>` |
| Re-stage assets (only if the volume was deleted) | `bash splice_lab/deploy/modal/stage_assets.sh` |

## Verify

* **Parity:** `python3 splice_lab/deploy/modal/parity_check.py --local http://127.0.0.1:8000 --remote <URL> --out <file>`.
* **Browser:** from `splice_lab/frontend`, run `E2E_PACE=1 node e2e/e2e.mjs <URL> <outdir>`. `E2E_PACE` keeps the
  suite inside the public rate limits.

## Limits

Each visitor is limited by IP to:
* 20 predictions per minute and 300 per hour;
* 4 paragraphs per minute and 40 per hour.

Across all visitors: 120 requests per minute, and at most 2 paragraphs generated at once. Further limits:
* prompts of at most 4,000 characters (127 tokens on GPT-2);
* request bodies of at most 32 KB.

**First visit after idle:** about 25 s while the models load. The page shows its loading state during that time.
