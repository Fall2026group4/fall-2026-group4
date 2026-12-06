# Splice Lab: run, verify, stop, restart

The SAE Faithfulness presentation demo has three parts:
* a FastAPI backend that runs GPT-2 Small with an SAE reconstruction spliced in;
* a React site;
* verified research data.

Progress and decisions are in `splice_lab/PROGRESS.md`. The plan is `docs/2026-12-05_DEMO_FRONTEND_BACKEND_PDF_PLAN.md`.

```
splice_lab/
  backend/          config, catalog, service (the computation), server (FastAPI), verify (gates), record_fallback
  scripts/          run_backend.sh, run_frontend.sh, export_research.py
  data/             catalog.json, research.json, verification_report.json, fallback/   (served to the site)
  frontend/         Vite + React + Tailwind site; e2e/e2e.mjs browser test
  .env              machine-local paths (gitignored)
```

## One-time setup (already done on the EC2 instance)

* **Isolated venv:** `~/sae-project/splice-lab-venv`.
  * Created with `/usr/bin/python3.14 -m venv --without-pip`.
  * A file `zz_research_venv.pth` adds `~/sae-project/venv/lib/python3.14/site-packages`, so the research venv is reused
    read-only.
  * fastapi, starlette, annotated_doc and uvicorn were installed into this venv only, with
    `pip install --no-deps --target`.
* **Frontend:** `cd splice_lab/frontend && npm ci`. Node 22.12 comes from `~/.nvm`.
* **`splice_lab/.env`** sets `SPLICE_LAB_ARTIFACT_ROOT`, the checkout that holds the gitignored checkpoints and
  activation caches. The backend only reads from it.

## Run (tmux session `sae-demo`)

**One command:** `~/sae-project/splice-lab/splice_lab/scripts/start_tmux.sh` creates the session and starts both servers.
It does nothing if the session already exists.
* The page renders at once.
* The backend reports `starting` for about 25 s after a cold boot, then turns LIVE by itself.

**Start automatically after a reboot or EC2 stop/start.** tmux does not survive either. Add this once:

```bash
(crontab -l 2>/dev/null; echo '@reboot $HOME/sae-project/splice-lab/splice_lab/scripts/start_tmux.sh >> $HOME/sae-project/splice-lab/splice_lab/logs/start_tmux.log 2>&1') | crontab -
```

To start the two servers by hand instead:

```bash
tmux attach -t sae-demo                    # windows: implementation, backend, frontend, verification, logs
# backend window:
cd ~/sae-project/splice-lab && splice_lab/scripts/run_backend.sh            # 127.0.0.1:8000
# frontend window:
cd ~/sae-project/splice-lab && splice_lab/scripts/run_frontend.sh           # 127.0.0.1:5173 (build + preview)
```

The site proxies `/v1` to the backend, so the laptop needs only one tunnel:

```bash
# on the laptop
ssh -N -L 5173:127.0.0.1:5173 <user>@<ec2-host>      # add -i <key.pem> as usual
# then open http://localhost:5173
```

The status chip at the top right shows where the numbers come from:
* **LIVE:** the backend is up and verified for the running code.
* **RECORDED:** the backend is unreachable or unverified. The site replays saved outputs of the verified backend for 4
  prompts × 25 SAEs.
* **OFFLINE:** there is no backend and no recording.

Use "use recordings" in the header to rehearse the fallback.

## Verify (required before the backend serves anything)

```bash
source splice_lab/.env; export SPLICE_LAB_ARTIFACT_ROOT
$SPLICE_LAB_VENV/bin/python -m pytest -q splice_lab/backend/tests     # 10 CPU unit tests
$SPLICE_LAB_VENV/bin/python -m splice_lab.backend.verify               # gates G1–G17, about 30 min on the A10G
$SPLICE_LAB_VENV/bin/python -m splice_lab.backend.record_fallback      # after verify passes
$SPLICE_LAB_VENV/bin/python splice_lab/scripts/export_research.py      # research.json from committed results
```

* `verify` writes `data/verification_report.json` with the hash of every file that defines the computation.
* `/v1/next-token` answers 503 unless that report passed for exactly the code that is running.
* So any code change requires re-verification, and then a backend restart.

Frontend checks, with the backend and site running:

```bash
cd splice_lab/frontend && npx vitest run && node e2e/e2e.mjs http://127.0.0.1:5173 ../screenshots
```

## Stop and restart

* **Stop:** press Ctrl-C in the `backend` or `frontend` tmux window.
* **Restart:** press up-arrow and Enter in the same window.
* **If a port is still taken:** run `fuser -k 8000/tcp` or `fuser -k 5173/tcp`.
* **After an SSH disconnect:** nothing stops, because tmux keeps both servers running. Re-open the tunnel and reload
  the page.

## Data integrity rules

* No checkpoint is ever served or committed. The GoT-fine-tuned checkpoints are held back (see
  `docs/checkpoint_release/LICENSING.md`), so the backend binds to 127.0.0.1 only.
* The site has no hardcoded scientific numbers. Values come from:
  * the live API;
  * `data/fallback/`, outputs of the verified backend that are checked to reproduce;
  * `data/research.json`, read from committed result files, where every value carries an evidence label and its
    source file's SHA-256.
* Verification and recording read OWT validation rows only. No test row is read.
