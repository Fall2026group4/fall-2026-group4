# SAE Faithfulness website: build, run, verify

A static research website (React + Vite + Tailwind, dark theme) with five sections: Overview, Architecture,
Next-token prediction, Results and Limitations. It has no backend. The site is built from two verified data files,
which are imported at build time:

| File | Written by | Contents |
|---|---|---|
| `data/research.json` | `scripts/export_research.py` | Research numbers read from committed result files. Each value carries its source path, that file's SHA-256 and an evidence label. |
| `data/examples.json` | `scripts/build_examples.py` | GPT-2 next-token predictions without and with the SAE, for 12 fixed prompts. |

Progress, decisions and the live-inference investigation are in `splice_lab/PROGRESS.md`.

```
splice_lab/
  backend/     service.py (verified splicing computation), verify.py (gates G1–G17), catalog, tests
  scripts/     build_examples.py, build_site_diagram.py, export_research.py, run_frontend.sh, start_tmux.sh
  data/        research.json, examples.json, verification_report.json, catalog.json
  frontend/    the site; e2e/e2e.mjs browser test
  pdf/         research-explanation PDF and number checker
```

## Run

```bash
~/sae-project/splice-lab/splice_lab/scripts/start_tmux.sh
```

* This starts the tmux session `sae-demo` and serves the site on `127.0.0.1:5173`. It does nothing if the session is
  already running.
* Start-up takes about 5 s (type check, build, then `vite preview`).
* Attach with `tmux attach -t sae-demo`. Stop with Ctrl-C in the `site` window.

To view the site from a laptop, use either:
* **VS Code Remote-SSH:** forward port 5173 in the Ports panel.
* **SSH:** run `ssh -N -L 5173:127.0.0.1:5173 <user>@<ec2-host>`.

Then open http://localhost:5173.

**Start after every reboot.** tmux does not survive a reboot or an EC2 stop/start. Add this crontab entry once:

```bash
(crontab -l 2>/dev/null; echo '@reboot $HOME/sae-project/splice-lab/splice_lab/scripts/start_tmux.sh >> $HOME/sae-project/splice-lab/splice_lab/logs/start_tmux.log 2>&1') | crontab -
```

## Rebuild the verified data (only if the research changes)

```bash
source splice_lab/.env; export SPLICE_LAB_ARTIFACT_ROOT
$SPLICE_LAB_VENV/bin/python -m pytest -q splice_lab/backend/tests          # 10 unit tests
$SPLICE_LAB_VENV/bin/python -m splice_lab.backend.verify                    # gates G1–G17, about 30 min on the A10G
$SPLICE_LAB_VENV/bin/python splice_lab/scripts/build_examples.py            # refuses to overwrite examples.json
$SPLICE_LAB_VENV/bin/python splice_lab/scripts/export_research.py
python3 splice_lab/scripts/build_site_diagram.py                            # site copy of the draw.io diagram
```

**What `build_examples.py` does.**
* It runs only if `verification_report.json` matches the code hash of the splicing computation.
* It computes each example with the verified research path: TransformerLens, the research `Splicer`, and the
  checkpoint SHA-256 checked against the registry.
* It recomputes each example independently: Hugging Face GPT-2, a hand-written SAE forward pass, and fp64 softmax.
* It fails unless every shown probability agrees within 1e-4.

**Site tests.** With the site running:

```bash
cd splice_lab/frontend && npx vitest run && node e2e/e2e.mjs http://127.0.0.1:5173 ../screenshots
```

**PDF.** Rebuild with `python splice_lab/pdf/build_pdf.py`, then check with `python splice_lab/pdf/check_pdf_numbers.py`.

## Data rules

* The site contains no hand-typed scientific numbers.
* No checkpoint is committed or served.
* Verification and examples read OWT validation rows and hand-written prompts only. No test row is read.
* The diagram is a recoloured copy of `architecture/diagrams/sae_faithfulness_architecture.svg`. The research file is
  not modified.
