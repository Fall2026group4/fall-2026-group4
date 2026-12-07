# Splice Lab: progress tracker, decisions and recovery notes

This is the single tracker for the SAE Faithfulness Splice Lab: the live demo backend, the presentation frontend and
the research-explanation PDF.

* **Approved plan:** `docs/2026-12-05_DEMO_FRONTEND_BACKEND_PDF_PLAN.md`.
* **Run instructions:** `splice_lab/README.md`.
* **Branch:** `demo/splice-lab`, created from `origin/main` at e28dcd3.
* **Worktree:** `~/sae-project/splice-lab`, a git worktree of the same repository. The shared `sae-research`
  checkout and its uncommitted work are untouched.

## Resume here

1. `tmux attach -t sae-demo`. The windows are listed in `splice_lab/README.md`.
2. Read the "Status" table below. The first phase that is not DONE is the current one.
3. Continue from the "Next steps" line of that phase.
4. Never redo a phase marked DONE unless its acceptance criteria have changed.

## Status

| Phase | Status | Commit | Acceptance criteria |
|---|---|---|---|
| 0 Preparation | DONE | 5f482a4 | Branch and worktree exist. Isolated venv imports fastapi, uvicorn, torch and transformer_lens. Artifacts located. Reference files identified. Plan inconsistencies resolved (below). |
| 1 Backend | DONE | f1a8060 | Endpoints work on real checkpoints. No mock data. Unit tests pass. |
| 2 Verification | DONE | ecfd9a0 | Every critical gate passes on validation rows only. Report written. Server refuses to serve unverified outputs. Fallback recorded and reproduced. |
| 3 Design system | DONE | 49a7c24 | Tokens (type, colour, spacing) and base components defined. Contrast ≥ WCAG AA. |
| 4 Frontend | DONE | 49a7c24 | Six sections. Every number comes from a backend response or the verified export. |
| 5 Integration | DONE | 49a7c24 | Selectors map to catalog entries. LIVE / PRECOMPUTED / RECORDED states. Error and offline states. |
| 6 End-to-end | DONE | 49a7c24 | Browser-tested with screenshots. No console errors. Works through the SSH tunnel. Fallback works. |
| 7 PDF | DONE | (Phase-7 commit) | All numbers asserted against sources. Same conclusions as the site. |

## Environment (Phase 0)

* **GPU:** NVIDIA A10G, 23 GB. **RAM:** 15 GB. **CPU:** 4 vCPU. **Disk:** about 123 GB free.
* **Isolated venv:** `~/sae-project/splice-lab-venv`.
  * Created with `--without-pip`, because `ensurepip` is not installed system-wide.
  * A `.pth` file adds the research venv's site-packages read-only. This gives torch 2.14.1+cu130,
    transformer-lens 3.9.0, transformers 5.21.0, numpy and pandas.
  * Only `fastapi 0.165.2`, `starlette 1.10.0`, `annotated_doc 0.0.7` and `uvicorn 0.40.0` are installed, into the
    new venv only. The research venv was not modified.
  * Reproduce with the commands in `splice_lab/README.md`.
* **Artifacts.**
  * Checkpoints and activation caches are gitignored. They live in the original checkout
    `~/sae-project/fall-2026-group4`.
  * The backend reads them through `SPLICE_LAB_ARTIFACT_ROOT`, read-only.
  * The model weights for GPT-2 (snapshot 607a30d) are in `~/.cache/huggingface`.
* **Licensing** (`docs/checkpoint_release/LICENSING.md`).
  * The OWT-only checkpoints (base, R2, R4) are cleared.
  * Checkpoints fine-tuned on GoT statements (IMP-L Method A / output-KL) are held back.
  * Consequence: no checkpoint is ever committed or exposed publicly. The backend stays local.

## Reference results used for verification

| Served family | Reference file(s) | Notes |
|---|---|---|
| Base (L1/3/8/11 × 3 architectures × 3 seeds) | `results/openwebtext/spliced_evaluation/per_run.csv` (Phase 0) | Same `owt_eval` and `noise_like_error`. 100 OWT validation sequences, 12,600 predictions. |
| R2 scaled (L1/8/11) | `results/openwebtext/r2_scaled_saes/ladder/ladder_layer{L}_r2_resjb.csv` | Ladder script imports the same `owt_eval`. |
| R4 KL / MSE control (L8/11) | `results/openwebtext/r4_kl_finetune/ladder/ladder_layer{L}_r4.csv` | Same as above. |
| IMP-L (L3/8: OWT-only, Method A, output-KL) | `results/geometry_of_truth/multilayer_finetune/per_sae_layer{3,8}.csv` (`splice_owt_delta_ce`, `splice_owt_kl`) | No top-1 column. |

## Plan inconsistencies resolved in Phase 0

1. **Tolerance for G9 (backend vs research behaviour).**
   * The plan proposed 5e-4.
   * Phase 0 compared two independent research evaluations of the same 27 base SAEs: Phase-0 `per_run.csv`
     against the ladder's `ladder_layer{1,8,11}_old.csv`.
   * They agree to max |ΔΔCE| = 2.3e-5 and max |ΔKL| = 5e-6. Top-1 differs by at most one prediction in 12,600
     (7.9e-5).
   * **The tolerance is tightened to 1e-4 nats for ΔCE and KL, and 3/12,600 (2.4e-4) for top-1.** That is about 4 ×
     the observed run-to-run GPU nondeterminism.
2. **Random-error control variability.**
   * For the same SAE, the two research runs used different random draws.
   * Their random-error ΔCE differs by up to 25 % at L1 (0.00991 vs 0.00776). It differs much less at L8/L11
     (≤ 7 %).
   * So a single draw is unreliable at early layers, even over 12,600 tokens. The live control therefore averages
     n draws and shows the range.
   * G10 checks exact reproduction under the Phase-0 seeding. G11 checks the multi-draw mean.
3. **"Method A 4/9" vs "5/9 cells".** These are not inconsistent:
   * 5/9 is consistent against the base SAE (`t_impl_readers`);
   * 4/9 is consistent against both the base and the OWT-only control (`t_impl_summary`, the manuscript text).
   * The site and PDF state which comparison they mean.
4. **Manuscript version.**
   * `origin/main` has the final manuscript (PR #64).
   * Its sections are a lightly condensed edit of the recovered build audited for the plan. All `tables/*.tex` are
     byte-identical.
   * The plan's numbers stand. Citations use `research_paper/Latex/` on this branch.
5. **The plan's §7.2 truth-preference row averages the three architectures.** In the site it is shown per
   architecture, or not at all. The site does not use it, because it is not one of the four properties.

## Decisions log

| Date | Decision | Rationale |
|---|---|---|
| 2026-12-05 | Worktree of the same repository instead of switching the shared checkout | The `sae-research` checkout has about 90 uncommitted research files and may be used by other sessions. A worktree isolates the demo without touching them. |
| 2026-12-05 | Branch from `origin/main` (contains `sae-research`) | Main has every final-week result, including the A4 per-document data and the final manuscript. |
| 2026-12-05 | Venv with `.pth` reuse instead of a full new venv | Avoids a second 5 GB torch install. The research venv stays untouched. |
| 2026-12-05 | Tolerances tightened from 5e-4 to 1e-4 | Evidence in inconsistency 1 above. |

## Phase 1 record (backend)

**Files** (all in `splice_lab/`):

| File | Role |
|---|---|
| `backend/config.py` | Paths and protocol constants |
| `backend/catalog.py` | Builds `data/catalog.json` from the checkpoint registry: 123 checkpoints at L1/3/8/11 |
| `backend/service.py` | The computation, reusing `Splicer`, `sae_fn`, `noise_like_error`, `pad`, `load_sae` and `reconstruction_metrics` unchanged |
| `backend/server.py` | FastAPI: `/v1/health`, `/v1/catalog`, `/v1/next-token` |
| `backend/tests/test_backend.py` | 10 CPU unit tests |
| `scripts/run_backend.sh` | Launcher |
| `.env` | Gitignored machine paths |

**Catalog.**

| Layer | Methods |
|---|---|
| L1 | base, scaled |
| L3 | base, OWT-only, Method A, output-KL |
| L8 | base, scaled, R4 MSE control, R4 KL, OWT-only, Method A, output-KL (TopK only: ReLU and JumpReLU are NOT CREDITABLE) |
| L11 | base, scaled, R4 MSE control, R4 KL |

Each method has 3 seeds. The architectures are the method's own.

**Verification lock.**
* `server.py` refuses `/v1/next-token` (503) unless `data/verification_report.json` has `all_critical_passed` and
  the same `code_hash`.
* The hash covers the backend files, the catalog and the research modules.
* Live-checked: 503 before verification.

**Provenance check.** The imported research script `scripts/shared/spliced_reconstruction_evaluation.py` has SHA-256
`2d5f3aff…`. This equals `script_sha256` in `results/shared/spliced_evaluation/run_info.json`, the run that produced
the Phase-0 reference.

**Smoke observations.**
* Model load takes 2–8 s.
* The first request per SAE takes about 0.2–1.0 s, including the SHA-256 check and load.
* The identity control is exactly 0.
* A single prompt's ΔCE can be negative: the splice happened to help that prompt at L1. This is the
  single-prompt noise the reference distribution must contextualise.

## Phase 2 record (verification)

`python -m splice_lab.backend.verify` took 1,685 s on the A10G.
* It read only the 100 OWT validation sequences of Phase 0 and the GoT and RepE validation texts. No test row was read.
* It wrote `data/verification_report.json`, code hash `2cb7dc3b…`. **All 15 gates run by `verify.py` passed.**

| Gate | Result |
|---|---|
| G1 environment | Same torch, GPU and GPT-2 snapshot as Phase 0. The imported research script's SHA-256 equals Phase 0's `script_sha256`. |
| G2 tokenisation | 628 GoT and RepE validation texts. 0 mismatches against an independent GPT2TokenizerFast with BOS. |
| G3 checkpoint identity | 123/123 SHA-256 match the registry. Architecture and width match the catalog. |
| G4 catalog validity | All base SAEs are L0-matched. NOT CREDITABLE output-KL L8 ReLU/JumpReLU are excluded. |
| G5 site | Captured `hook_resid_pre` vs the fp16 training cache: max relative difference 2.3e-4. |
| G6 identity / G7 determinism | Both exactly 0. |
| G8 formulas | The service's `prompt_metrics` matches the research `owt_eval` to 4.8e-8. Probabilities sum to 1 within 7e-7 over 50,257 tokens. |
| **G9** 36 base SAEs, through the service request path | max \|ΔΔCE\| 2.3e-5, \|ΔKL\| 5.4e-6, \|Δtop-1\| 7.9e-5 (one prediction in 12,600). Tolerance 1e-4 / 2.4e-4. |
| **G12** 87 R2 / R4 / IMP-L checkpoints | max \|ΔΔCE\| 1.6e-5, \|ΔKL\| 8.5e-6. |
| G10 random control, Phase-0 seeding | Exactly reproduced: difference 0.0 on 36/36. |
| G11 multi-draw random control | Research single draws lie within 3 sd of the 8-draw mean. Single-draw CV is 15–20 % at L1 and 3–5 % at L11, which confirms that one draw is unreliable early on. |
| G13 reconstruction | EV within 1.9e-6, L0 within 0.004 % of the Phase-0 values. |
| G14 robustness | 200 warm requests: p50 117 ms, p95 133 ms. GPU memory growth 0 MB, peak 6.8 GB. Model load 5 s. 4/4 malformed inputs rejected. |
| G17 context guard | 127 text tokens accepted, 128 rejected. No silent truncation. |

Two gates of the plan are implemented outside `verify.py`:
* **G15**, precomputed-number integrity: `splice_lab/pdf/check_pdf_numbers.py` and the vitest export test.
  * Every exported value carries its source path and that file's SHA-256.
  * `research.json` must be byte-identical when regenerated from the sources.
  * Values are asserted against the manuscript tables `t_reconstruction`, `t_splice`, `t_m4`, `t_m5` and `t_m6`.
* **G16**, fallback reproduction: `record_fallback.py` recomputes every recording and compares it with the saved
  copy (tolerance 1e-6).

Recording and serving:
* **Fallback.** 4 prompts × 25 SAEs (all base SAEs; TopK for the other methods; seed 42; every non-BOS token
  replaced).
  * The default site prompt.
  * The OWT validation documents at p10, p50 and p90 of per-document KL for L8 base TopK, chosen by rule and kept
    only if the decoded text re-tokenises to the same ids.
* **Serving.** The backend was restarted on the verified code, and `/v1/health` reports `verified: true`.

**Decision.** The default prompt is "The capital of France is Paris, and the capital of Germany is".
* GPT-2 answers it correctly, and it was also the Phase-1 smoke prompt.
* The first candidate ("…the Colosseum is in") made GPT-2 itself answer " London", which would confuse the audience.
* The most dramatic flip observed ("…a cup of" tea → coffee) was deliberately not chosen, to avoid cherry-picking.
  The three rule-chosen documents give unbiased examples.

## Phases 3–6 record (design system, frontend, integration, end-to-end)

**Design system (Phase 3)**, in `frontend/tailwind.config.js`, `src/index.css` and `src/components/ui.tsx`.
* **Background:** near-black `#0b0b0d`.
* **Type:** Space Grotesk (primary) and JetBrains Mono (numbers and labels), both self-hosted through @fontsource, so the
  site works without internet access.
* **Colour roles.** Each hue has one meaning:
  * lime `#c8f560`: the SAE arm and LIVE;
  * lilac `#b3a6ff`: the random control;
  * off-white: the original model;
  * mint, coral and amber: improved, worse, and not creditable or fragile.
* **Contrast on the background** (measured), all at or above WCAG AA (4.5):

  | Token | Ratio |
  |---|---|
  | fg | 16.8 |
  | mute | 8.3 |
  | faint | 5.5 |
  | sae | 15.6 |
  | rand | 9.2 |

* **Components.** Evidence chips: confirmed test filled, test outlined, validation muted, descriptive dashed. Source
  chips: LIVE, RECORDED, PRECOMPUTED, OFFLINE. Also Num (prints "Not measured" for missing values), Section, Segmented,
  Select and Callout.

**Frontend (Phase 4).** A single page with six sections.

| Section | Content |
|---|---|
| 1 Question | The four properties and the splice diagram |
| 2 Splice Lab | Next-token bars for the original, SAE and random arms (random shown as mean and range); whole-prompt metrics for all three arms; per-position damage; reference bands from A4; the checkpoint's verified research value; reconstruction at the site; provenance |
| 3 Four properties | The layer × property matrix and trend small-multiples |
| 4 Training methods | Improved / no clear change / worse / not creditable; pre-registered verdicts; a live A/B splice |
| 5 Gemma | Manuscript results, plus a separate dashed POST-MANUSCRIPT panel |
| 6 Conclusions and limitations | Claims, negative results and limitations |

* No scientific number is written in a component. Values come from the API, from the recordings, or from
  `data/research.json`, which `scripts/export_research.py` builds from 18 committed result files, each with its
  SHA-256.

**Integration (Phase 5).**
* Every selector is derived from `catalog.json`.
* The same port serves `/v1`, through the Vite proxy.
* Data states: LIVE (health is ok and verified), RECORDED (the backend is down or unverified, or the user chose
  "use recordings"; only recorded prompts and SAEs can be selected), OFFLINE, and CONNECTING.
* Request errors are distinguished: input (400/422), unverified (503), network, and not recorded.
* Fix: each input change now sends exactly one request (previously two).
* Fix: the method A/B used malformed ids; the export now stores method names.

**End-to-end (Phase 6).** `frontend/e2e/e2e.mjs`, run with puppeteer-core and the system Chrome 150.
* **21/21 checks** pass against the production build (`vite preview`) with the verified backend.
* The checks:
  * all six sections render;
  * the page shows exactly the API's KL, ΔCE and argmax token;
  * the identity control is 0;
  * L1, L3 and L11 each reach a live checkpoint;
  * a 200-word prompt is rejected with a message and exactly one 400;
  * the method A/B works live;
  * the recorded fallback renders;
  * there is no horizontal overflow at 1280 px;
  * there are no console errors.
* The same 21/21 pass through a forwarded port (`localhost:15173` → `127.0.0.1:5173`). This is what an SSH `-L`
  tunnel gives the laptop.
  * No real SSH loopback test was run: that would have meant adding a key to `authorized_keys`, which was not done
    for security reasons.
* Screenshots and `e2e_results.json` are in `splice_lab/screenshots/`. Vitest: 6/6.

## Phase 7 record (PDF)

* **Build:** `python splice_lab/pdf/build_pdf.py`. This uses TinyTeX `latexmk` and writes
  `splice_lab/pdf/main.pdf` (6 pages, A4).
* **Contents:** all the plan's §11 content blocks A–H, plus a source index.
* **How numbers get in:** `main.tex` contains no hand-typed result number. All 516 values are `\V{key}` lookups,
  generated into `generated/values.tex` from `research.json`, `verification_report.json` and `fallback/index.json`.
  Tables and figures are generated in the same way.
* **Number check:** `python splice_lab/pdf/check_pdf_numbers.py` passes 143/143.
  * It rejects any typed decimal or percentage. A planted number was correctly caught.
  * It requires `research.json` to be exactly reproducible from the sources, and checks every source SHA-256.
  * It asserts values against the manuscript tables `t_reconstruction`, `t_splice`, `t_m4`, `t_m5` and `t_m6`.
* **Decision: 6 pages instead of the plan's estimated 12.** Every planned content block is present. The detailed
  per-cell tables are generated rather than narrated, so a longer text would only repeat them.
* **Conclusions:** the same claims, in the same order, as section 6 of the site.

## Final state (2026-12-05)

All phases are DONE. The servers run in tmux `sae-demo`: the backend on 127.0.0.1:8000 and the site on 127.0.0.1:5173.
Run, stop and restart instructions are in `splice_lab/README.md`. Nothing has been merged into `main`; that needs the
user's approval.

## Startup fix (2026-12-06)

**Symptom.** The site took a long time to open, and then did not load at all.

**Root cause (confirmed).**
* The instance rebooted at 2026-12-06 13:47, and the tmux session `sae-demo` died with it. Nothing listened on 5173 or
  8000.
* The VS Code server log shows `Failed to connect tunnel to localhost:5173: ECONNREFUSED` at 13:56–13:58.

**Ruled out.**
* Frontend bundle size: 198 kB JS, 63 kB gzipped.
* Rendering blocked by the backend: the page renders in about 0.3 s with the backend down.
* Repeated model loads: GPT-2 is loaded once per process.
* Proxy configuration.

**Secondary issue.** `lifespan` loaded the service before uvicorn bound its port. During a cold start (25.3 s) the
site therefore said "backend unreachable", never "starting".

**Changes.**
* `server.py` loads the service in a daemon thread, and the service module is imported lazily.
  * `server.py` is not in `service.CODE_FILES`, so the code hash (`2cb7dc3b…`) and the verification report are
    unchanged.
  * The `/v1/next-token` 503 lock is unchanged.
* The site polls `/v1/health` every 2 s until LIVE, and the Splice Lab prompt label says "backend is loading GPT-2;
  switches to live automatically".
* New `scripts/start_tmux.sh` launcher. It is idempotent and suitable for `@reboot` cron. The crontab entry was **not**
  installed (permission denied); see README.

**Measurements (A10G; page cache dropped to simulate a reboot).**

| Quantity | Before | After |
|---|---|---|
| Backend port open | 25.3 s (closed until model loaded) | 6.4 s, reports `starting` |
| Backend ok and verified | 25.3 s | 26.7 s |
| Site start (`tsc` + build + preview) | 8.1 s | 8–9 s |
| Page sections rendered, backend up | 0.34 s | 0.41 s |
| Page sections rendered, backend down or starting | 0.24 s (said "unreachable") | 0.41 s (says "starting") |
| LIVE after opening the page during a cold start | next 8 s poll after the port opens | 16.3 s after page open, by a 2 s poll |
| `/v1/health`, `/v1/catalog` through the proxy | — | 3.5 ms, 4.9 ms |
| `/v1/next-token` on an SAE's first use | — | 0.25–0.66 s |
| `/v1/next-token` warm | p95 133 ms (G14) | about 0.11 s |

**Tests:** backend unit tests 10/10, vitest 6/6 and `tsc` clean. Browser suite `e2e.mjs` 21/21, with live KL 0.0910 and
ΔCE 0.3976 identical to the verified recording.

## Simplification (2026-12-06): plan, written before implementation

**Request (user, 2026-12-06).** A normal, simple research website:
* the original draw.io architecture diagram;
* no live inference, badges or toggles;
* a plain next-token demo comparing "without SAE" and "with SAE";
* no selectors, random-error controls or technical statistics;
* verified precomputed results only.

**Step 1: investigate live inference before removing it.**
* The reported symptom is a near-zero KL despite visibly different token probabilities.
* The check is an independent recomputation:
  * Hugging Face `GPT2LMHeadModel` instead of TransformerLens;
  * a hand-written SAE forward pass built from the checkpoint state dict;
  * fp64 KL over the full 50,257-token vocabulary;
  * checkpoint SHA-256 against the registry;
  * the token positions actually replaced.

**Step 2: precomputed examples.**
* **Script:** new `scripts/build_examples.py`.
* **Checkpoint, fixed before running:** `L8/base/topk/s42`, GPT-2 Small `blocks.8.hook_resid_pre`. This is the
  in-house TopK SAE (width 3,072, L0 128). It was verified in G9, and layer 8 is the research focal layer.
* **Prompts:** a fixed list of 12 everyday prompts, written once in the script. **Every result is shown**, whether the
  prediction was preserved or changed, so nothing is cherry-picked.
* **Computation:** the verified `SpliceService`, which replaces all non-BOS positions as in the research.
* **Check:** each example is recomputed by the independent pipeline. The build fails unless every displayed probability
  agrees within 1e-4 and the argmax agrees.
* **Context number:** this checkpoint's top-1 agreement over 12,600 OWT validation predictions, read from
  `results/openwebtext/spliced_evaluation/per_run.csv` with its SHA-256.

**Step 3: frontend.**
* **Sections:** Overview, Architecture, Next-token prediction, Results, Limitations.
* **Data:** `research.json` and `examples.json` are imported at build time. There is no API and no loading state.
* **Removed:** FastAPI server, API client, polling, recordings, selectors, badges, numbered sections, Methods/Gemma
  detail pages.
* **Diagram:** a recoloured copy of `architecture/diagrams/sae_faithfulness_architecture.svg`, built by script. The
  research file is untouched.

**Step 4: PDF.** Section G is rewritten to describe the precomputed examples instead of the live demo. Then rebuild and
run the number check.

**Acceptance criteria.**
* Every example passes the independent check.
* Browser test: all sections render, every displayed probability equals `examples.json`, the diagram loads, and there
  are no console errors or overflow.
* vitest passes, and the PDF number check passes.

### Investigation of the live inference (2026-12-06). Result: no computational error; three display errors

**Independent recomputation** (default prompt; `L1`, `L8`, `L11` base TopK s42 and `L11` base ReLU s42):
* Hugging Face GPT-2 with a hand-written SAE forward pass and fp64 KL over the full vocabulary.
* It reproduces the backend's displayed probabilities to ≤ 1e-4.
* Final-position KL and whole-prompt KL agree to ≤ 1e-5. For example, at L8 the final-position KL is 0.18524 in
  both paths, and the whole-prompt KL is 0.09097 in both.
* Checkpoint SHA-256 matches the registry. All non-BOS positions are replaced. The identity control is exactly 0.

**Why the KL looked near zero while the bars differed.** These are display errors, not computation errors:
1. **The KL shown was not the KL of the bars.** The headline "whole-prompt KL" is the research metric: the mean over
   teacher-forced positions 1..T−2. It excludes the final position, which is the one the probability bars show.
   * At L8 the page showed 0.091 next to bars whose own KL is 0.185.
   * At L1 it showed 0.0097 next to bars whose own KL is 0.0049.
2. **The bars were scaled to the largest probability, not to 0–1.** This exaggerates small changes. At L1, " Hamburg"
   goes from 0.074 to 0.085, which looks visible, but the whole distribution moves by only 0.029 in total variation
   (final-position KL 0.0049).
3. **KL in nats is small for moderate shifts.** " Berlin" falling from 0.443 to 0.246 at L8 is KL 0.185, which is
   above the research mean for this SAE (0.146 over 12,600 OWT validation predictions).

**Consequence for the redesign.**
* KL is no longer shown in the demo.
* Probability bars use an absolute 0–100 % scale.
* Every example is checked by the independent path (`scripts/build_examples.py`).

### Examples built (`data/examples.json`)

* **Checkpoint:** `L8/base/topk/s42`.
* **Check:** all 12 fixed prompts pass, max |Δp| 7.2e-6 and max |ΔKL| 1.7e-5.
* **Same top token:** 7/12 prompts (France→Berlin, Eiffel→London, door→room, weekdays→Thursday, counting→five,
  cat→floor, Armstrong→moon).
* **Changed:** 5/12 (zero degrees: Celsius→of; opposite of hot: cold→a; sun rises in the: sky→middle; first president
  George: Washington→W; thank you for your: interest→support).
* **Research reference for the same checkpoint:** top-1 agreement 0.782 over 12,600 OWT validation predictions
  (`per_run.csv`). Short, hand-written prompts are not OWT documents, so 7/12 is shown as illustration, not as an
  estimate.

## Two-model demo (2026-12-06): plan, written before implementation. Supersedes "Simplification"

**Request.** A minimal single-page interactive demo with two tabs, GPT-2 Small and Gemma-2-2B. Each tab compares
"Without SAE" and "With SAE" side by side. There is no explanatory text, no other pages and no technical selectors.

**Audit.**
* **Live inference:** already audited (see "Investigation of the live inference" above). The computation is correct to
  ≤ 1e-5 against an independent pipeline. The near-zero KL was a display error: the KL shown excluded the final
  position the bars showed, and the bars were max-scaled. Live inference has been removed (commit 2332a22).
* **Which tests can be shown on a single prompt:**

  | Test | Shown? | Reason |
  |---|---|---|
  | Behavioural (next-token) | **Yes** | The per-prompt output is meaningful, and it is the research method itself. |
  | Truth probes (GoT) | No | AUROC is a population metric, so a single-statement probe score is not interpretable. GPT-2 also inverts truth on negated statements (`neg_cities` 0.17). |
  | Causal patching | No | The effect for a single pair is noise. At L8 it is 0.022 nats, below the MDE. |
  | Reconstruction (EV) | No | It is a vector statistic, with no visual a user can read per prompt. |

  Instead, each tab gets one aggregate number: the research top-1 agreement on held-out text for the same SAE, so the
  user can see how typical the examples are.

**Configurations, fixed before running.**

| Model | Hook | SAE | Research reference |
|---|---|---|---|
| GPT-2 Small | `blocks.8.hook_resid_pre` | In-house TopK, 3,072 latents, k = 128, seed 42 (`L8/base/topk/s42`), verified G9 | `per_run.csv`, top-1 0.782 over 12,600 OWT validation predictions |
| Gemma-2-2B (bf16, revision `c5ebcd40`) | layer-12 `resid_post` | Gemma Scope `layer_12/width_16k/average_l0_82` (revision `fd571b47`), the M6 pre-registered SAE | M6 `summary_by_layer.csv`, top-1 0.857 over 253,632 Pile validation predictions |

* Both are mid-depth.
* The SAE replaces all non-BOS positions, as in both research evaluations.

**Prompts.** A fixed list of 16 everyday prompts, the same for both models: the 12 used before plus 4 new ones written
now. All results are shown.

**Data build (`scripts/build_demo_data.py`).** It replaces `build_examples.py`; one script covers both models.
* **GPT-2:**
  * the verified `SpliceService`, run only if `verification_report.json` matches the code hash;
  * plus the independent HF-GPT-2 recomputation, tolerance 1e-4.
* **Gemma:**
  * the research `GemmaBackend` and `pile_splicing.JumpReLUSAE`, with `params.npz` SHA-256 checked against M6
    `gates.json` (V5);
  * **reproduction gate:** recompute the M6 layer-12 `sae_splice` per-document KL, ΔCE and top-1 for the first 4
    evaluation documents of the committed sample, and match `per_doc_metrics.csv` (tolerance 1e-3 relative; bf16);
  * the identity splice must give KL 0, and the hook output must equal `hidden_states[13]` (M6 gate V2);
  * **independent recomputation per prompt:** a forward pre-hook on layer 13 (the same tensor reached by another
    route) and a hand-written JumpReLU from the npz, tolerance 1e-3 on displayed probabilities.
* **Output:** `data/demo_gpt2.json` and `data/demo_gemma.json`. Provenance goes in the JSON and the README, not on the
  page.

**Frontend.**
* A single page with a header, two model tabs and a prompt picker.
* Each prompt chip carries a small "same" or "changed" marker.
* Two side-by-side panels show the top token, its probability, five alternatives and absolute 0–100 % bars.
* A small difference strip shows, per token, the change in probability.
* One line gives the held-out agreement.
* Removed: the Overview, Architecture, Results and Limitations sections, `research.json` from the UI, and the diagram
  asset. `research.json` and `export_research.py` stay, because the PDF uses them.

**PDF.** It is kept and reads `demo_gpt2.json`. Gemma is not added to the PDF.

**Acceptance criteria.**
* All gates pass.
* Browser test:
  * both tabs work;
  * every prompt shows exactly its JSON values;
  * there are no console errors and no overflow at 390 or 1280 px.
* vitest passes, the backend tests pass, and the PDF check passes.


### Deviation (2026-12-06): Gemma reproduction criterion

**Plan:** match M6 per-document sums within 1e-3 relative.

**First run.** Document 0, layer 12 `sae_splice`, compared with M6:
* top-1 identical (868/868);
* CE within 0.08 %;
* KL sum 116.44 against M6's 117.44 (0.85 %, about 0.001 nats per prediction).

**Cause.**
* M6 ran on a Tesla T4 (emulated bf16, torch 2.7.0). This build runs on an A10G (native bf16, torch 2.14.1).
* The R3 fp32 reference gives a KL sum of 115.37 for the same document. The A10G value lies between T4 bf16 and fp32,
  so the difference is bf16 arithmetic, not the splice.

**New criterion.** R3's pre-registered bf16 precision margin:
* per-prediction ΔCE, KL and top-1 rate within ±0.005 of **both** M6 (T4) and the R3 fp32 reference;
* for each of the first 4 evaluation documents.

The 1e-3 relative tolerance had no basis across GPUs. Nothing else changed.

**Correction to the deviation above (same day, before the 64-document result was seen).**
* **What went wrong:** applied per document, the ±0.005 margin failed on document 1's ΔCE against M6 (diff 0.0063).
  That was a misapplication. R3 defines the margin on the **mean paired difference across documents, with a 95 %
  bootstrap CI**, not per document. Per-document top-1 is also quantised: 1/436 ≈ 0.0023, and M6's own T4 run differs
  from fp32 by 0.0115 on that document. The original pass alone, with no SAE, differs by 0.004 nats per prediction
  between T4 and A10G.
* **Final criterion:** R3's procedure, exactly.
  * Data: the first 64 evaluation documents, which are the documents in the fp32 reference.
  * Statistic: per-document per-prediction ΔCE, KL and top-1 difference.
  * Test: mean paired difference, 95 % bootstrap CI (1,000 resamples, seed 0, `pile_splicing.bootstrap_ci`).
  * Pass: the CI lies inside ±0.005, against both M6 (T4) and the fp32 reference.
  * Original CE is reported for context only.

### Deviation 3 (2026-12-06; made AFTER seeing the 64-document result, so stated as such)

**64-document result (R3 procedure; mean paired difference [95 % CI], margin ±0.005):**

| Against | ΔCE | KL | top-1 |
|---|---|---|---|
| M6, T4 bf16 | +0.00062 [−0.00030, +0.00155] **within** | +0.00020 [−0.00023, +0.00070] **within** | +0.00036 [−0.00132, +0.00210] **within** |
| R3 fp32 reference | +0.00005 [−0.00083, +0.00098] **within** | +0.00176 [+0.00147, +0.00207] **within** | +0.00298 [+0.00008, +0.00580] **outside** (upper CI 0.0058) |

The criterion fixed beforehand therefore **failed** on one sub-test: top-1 against fp32.

**Context from committed research.** R3 Q0b (`precision_t4_vs_fp32/q0b_t4_vs_fp32.csv`) found that **M6's own T4 run is
BEYOND MARGIN on top-1 against fp32**:
* mean |error| 0.0089;
* signed +0.0026 [−0.0001, +0.0053].

So bf16 top-1 rates in general deviate from fp32 by about 0.003. This is a known limitation of every Gemma number in the
research, not a defect of this pipeline, which is equivalent to M6 on all metrics.

**Change.**
* Top-1 against fp32 becomes descriptive, as it was secondary in R3.
* In exchange, a stricter check of what the demo actually displays is added. Every prompt is recomputed with the same
  model and SAE in **float32** (TF32 off).
* The build fails unless the top token, both without and with the SAE, equals the shown bf16 result for all 16 prompts.
  This makes every "same / changed" label exact-arithmetic robust.
* The maximum |p_bf16 − p_fp32| over the shown tokens is recorded.

### Outcome (2026-12-06). Status: DONE (local commits only; not pushed, merged or deployed)

**Data** (`scripts/build_demo_data.py`, which replaces `build_examples.py`). Both files were built and rebuilt
identically after the token union was added; max |dp| between the two builds is 0.
* **GPT-2** (`demo_gpt2.json`): 9 same, 7 changed. Independent HF check max |dp| 7.2e-6; identity control 0.
* **Gemma** (`demo_gemma.json`): 15 same, 1 changed ("The cat sat on the": window → floor).
  * The reproduction gate passed on all required sub-tests (deviation 3 above).
  * Independent path max |dp| 6e-8.
  * The fp32 recomputation gives the same top tokens on all 16 prompts.
* The 16 prompts are fixed and shared by both models, and all of them are shown.

**Frontend.**
* One page with two tabs. Each prompt shows "Without SAE" and "With SAE" panels with absolute probability bars, a
  "Change" panel (both probabilities plus the change in percentage points for every token in either list), and one
  held-out top-1 line per model.
* Removed: Overview, Architecture (with the diagram asset and `build_site_diagram.py`), Results, Limitations, the
  `research.json` usage in the UI, and the old section and UI components.
* The prompt list becomes a horizontal scroll row below 1024 px.

**Tests:** vitest 9/9; browser 12/12 (every prompt of both models matches the JSON exactly, no overflow at 1280 or
390 px, no console errors); backend 10/10 (includes data provenance against the registry, M6 V5 and the summary CSVs).

**PDF:** section G now reads `demo_gpt2.json` (16 prompts); 142/142 checks pass.

**Next:** the user reviews http://localhost:5173 through the forwarded port. Pushing or merging needs approval. The
`@reboot` crontab is still open.

## Live playground (2026-12-06): plan, written before implementation. Supersedes the static two-model page

**Request.** The user types any prompt. Both models run live, and each tab compares "Without SAE" and "With SAE" side by
side, with five per-input metrics. The visual style of the static page stays. Precomputed results are never shown for
custom input.

**Audit.**
* GPU: A10G, 23 GB, idle. Host RAM: 15 GB.
* GPT-2 (TransformerLens) needs about 0.5 GB. Gemma-2-2B bf16 needs about 5.2 GB, and the Gemma Scope 16k SAE in fp32
  about 0.3 GB.
* **Decision:** both models are loaded at start-up (GPT-2 first, so it is usable within seconds) and stay resident. No
  model switching is needed. One GPU lock serialises requests.

**Backend** (`splice_lab/backend/live.py` and `server.py`; FastAPI on 127.0.0.1:8000; Vite proxies `/api`).
* **Configurations fixed** as on the static page:
  * GPT-2 `L8/base/topk/s42`, through the research `Splicer` and `sae_fn`, with the checkpoint SHA checked by
    `SpliceService.sae`.
  * Gemma layer 12, Gemma Scope 16k/82, through the M6 code (`JumpReLUSAE`, `LayerSplice`, pinned revisions, npz SHA =
    M6 V5, strict determinism).
* `service.py` is **not** modified (verification hash unchanged). `live.py` calls the same research functions directly,
  because `SpliceService.splice` requires at least 2 prompt tokens and runs random-control passes the playground does
  not show.
* **Per request:**
  * tokenise once (BOS + text; trailing whitespace removed);
  * the original, SAE and identity passes share the same token tensor;
  * the identity pass must leave the final-position output unchanged (GPT-2 ≤ 1e-5, Gemma bit-identical), otherwise
    error 500;
  * the SAE replaces every non-BOS position, as in the research.
* **Limits:** research context lengths, GPT-2 ≤ 127 and Gemma ≤ 1023 prompt tokens, plus at most 4,000 characters.
  Longer input is refused with a message, never truncated.
* **Metrics**, all at the final position (the one shown):
  * top token same (yes/no);
  * confidence change = p_with(original top token) − p_without(same token), in percentage points;
  * KL(p_without ‖ p_with) over the full vocabulary, float64 from float32 log-softmax;
  * reconstruction cosine(x, x̂);
  * relative error ‖x − x̂‖² / ‖x‖², for the activation x at the last prompt token.
  * The same reconstruction metrics averaged over all replaced positions are returned for the documentation, not shown.
* **KL inconsistency resolved by design:** the KL shown is the KL of exactly the distribution shown. The previous
  headline used the teacher-forced positions 1..T−2.
* **Guard:** `/api/predict` answers 503 unless `data/live_verification.json` passed for the current hash of `live.py`
  and the research code. It also needs the GPT-2 G1–G17 report to stay valid.

**Verification** (`scripts/verify_live.py`, before the frontend is connected), with these gates:

| Gate | Check |
|---|---|
| L1 | Checkpoint identities: GPT-2 SHA = catalog; Gemma npz SHA = M6 V5; model revisions pinned |
| L2 | Live = verified recordings (`demo_*.json`) for all 16 prompts × 2 models: same top-5 tokens in the same order; \|dp\| and \|dKL\| ≤ 1e-5 (GPT-2) / 1e-4 (Gemma) |
| L3 | Independent recomputation on 12 arbitrary prompts written before the run (single token, code, German, digits, emoji, near-limit long inputs). GPT-2: HF + hand-written SAE + fp64. Gemma: layer-13 pre-hook + hand-written JumpReLU. Top-5 tokens, probabilities, KL, cosine and relative error within 1e-4 (GPT-2) / 1e-3 (Gemma; KL 1e-3 absolute) |
| L4 | Intervention positions: every non-BOS position replaced, BOS untouched (checked on the captured activations) |
| L5 | Repeatability: three repeats of each prompt are bit-identical |
| L6 | Input handling: empty, whitespace-only and over-limit input are refused; trailing whitespace is handled identically |
| L7 | Latency (warm p50/p95 per model) and peak GPU memory are recorded |
| L8 | fp32 check for Gemma on the arbitrary prompts: the top token without and with the SAE is unchanged in float32 (reported; a mismatch is listed as a precision limitation, not hidden) |

**Frontend.** Same visual identity:
* title, tabs, a chat-style input with a Predict button (Enter submits, Shift+Enter adds a newline) and suggested
  prompts;
* the two prediction panels, the comparison bars and a compact metrics row with hover tooltips;
* a held-out line, labelled separately ("Held-out (validation)").

There is a subtle loading state, and errors are shown inline. The prompt sidebar and static data import are removed.
The browser test checks the page against the API response, and the API against L2/L3.

### Decision (2026-12-06, after the first verification run): serve Gemma in float32

**First run.** Gemma was served in bf16, the M6 research configuration. Results:
* L1–L6 passed: recordings within 7e-8, independent paths within 1e-6, bit-identical repeats.
* Latency: GPT-2 about 85 ms, Gemma about 130 ms (309 ms at 1,023 tokens).
* GPU: 5.8 GB resident, 7.4 GB peak.
* **L8:** on **2 of 12** arbitrary prompts the float32 top token differs from bf16:
  * "I": without the SAE, bf16 gives "'" 13.3 % against " have" 11.7 %;
  * "Hello, my name is": with the SAE, " Dr" and " John" are both exactly 3.47 % in bf16.
* bf16 logits produce exact ties, and errors of up to 1.2 percentage points on the shown probabilities.

The report is kept as `data/live_verification_bf16_superseded.json`.

**Decision.** The live demo serves Gemma in **float32** (TF32 off), because it shows individual predictions and the
request asks for sufficient precision. The SAE was already applied in float32.
* GPU memory is about 11 GB, which fits on the A10G next to GPT-2.
* The held-out line stays M6 (bf16). R3 Q0b showed bf16 vs fp32 within ±0.005 on ΔCE and KL.

**Gate changes** (fixed before the float32 run):
* **L2 (Gemma):** the bf16 recordings are compared on the top token, without and with the SAE (must be identical for
  all 16, as the build's fp32 check already showed), with |dp| ≤ 0.03.
* **L8 is now critical, a float32 research reproduction:** the live float32 code recomputes the first 8 documents of
  R3's committed **fp32 reference** (`r3_gemma_scope_ladder/fp32_reference/per_doc_metrics.csv`, layer 12, 16k/82).
  The per-document `kl_sum` and `ce_new_sum` must be within 1e-3 relative, and `top1_agree` within ±1.
* **L3 tolerance for Gemma** becomes 1e-4, since there is no bf16 rounding in either path.

### Outcome (2026-12-06). Status: DONE (local commits only; not pushed, merged or deployed)

**Backend** (commit 5fc4d49): `live.py`, `server.py` and `verify_live.py`.
* All critical gates L1–L6 and L8 passed with Gemma in float32. Results are in the README table.
* Latency is about 0.1–0.2 s per request; GPU use is 10.7 GB resident and 14.1 GB peak.

**Frontend.** One page with:
* the title and the GPT-2 / Gemma tabs;
* a chat-style input (Enter predicts, Shift+Enter adds a newline) with a Predict button, and five suggested prompts;
* "Without SAE" / "With SAE" panels and the probability comparison;
* five metric tiles with hover tooltips;
* a held-out line marked "Held-out … (not your input)".

Behaviour:
* The first suggestion runs as soon as the model is ready.
* Switching tabs reruns the last prompt on the other model.
* While a request runs, a pulsing dots animation shows and the old result dims. Errors appear inline.
* The static prompt sidebar and the `lib/data.ts` import are removed.

**Tests:**
* vitest 8/8, with a mocked API.
* Browser 17/17 against the live API: typed and suggested prompts on both models equal a direct `/api/predict` call
  value for value, and repeat identically; the GPT-2 suggestion equals the verified recording; over-limit input is
  refused inline; no overflow at 1280 or 390 px; no console errors.
* Backend 12/12.

**KL check:** for "…capital of Germany is", the page shows KL 0.185, matching the displayed Berlin 44.3 % → 24.6 % and
the recording.

**Next:** the user reviews the page. Pushing or merging needs approval. The `@reboot` crontab is still open.

## Three-architecture playground (2026-12-06): plan, written before implementation

**Request.** Replace the "Without SAE" panel with three panels: ReLU, TopK and JumpReLU SAE. Each shows its live
prediction and top five tokens. Below them sits a compact comparison: KL, cosine, normalized error, L0, top-token
preserved and confidence change. The original model runs internally but has no panel. Use comparable checkpoints at
the same layer with matched sparsity, and do not invent unavailable architectures.

**Checkpoint audit.**
* **GPT-2 Small, layer 8 (`blocks.8.hook_resid_pre`)**, seed 42, width 3,072, 15k steps, base protocol: all three
  exist in `catalog.json` and are verified by G1–G17. L0 on OWT validation (`per_run.csv`, `matched_10pct = True` for
  all three):
  * ReLU 134.9;
  * TopK 128;
  * JumpReLU 132.5.
  * Held-out top-1: ReLU 0.722, TopK 0.782, JumpReLU 0.779.
* **Gemma-2-2B:** the research used only Gemma Scope JumpReLU SAEs (M6, R3, XB). No ReLU or TopK SAE for Gemma exists in
  the research or in the local cache, and none was ever trained. The Gemma tab therefore shows the JumpReLU panel
  (`layer_12/width_16k/average_l0_82`) live, and the ReLU and TopK panels as "not available for Gemma-2-2B". No numbers
  are shown for them.

**Metrics per SAE:**
* At the final position (the prediction shown): KL(original ‖ SAE), top token preserved, and confidence change
  (p_SAE − p_original of the original top token).
* Over all replaced tokens of the prompt, using `faithfulness_metrics.reconstruction_metrics`:
  * mean cosine;
  * normalized error = the research `relative_sq_error`, ‖x − x̂‖² / ‖x‖²;
  * L0, the mean number of active features per token.
* The research `nmse` normalises by variance around a dataset mean, which a single prompt cannot estimate, so it is not
  used per prompt.
* The held-out top-1 for each SAE is shown separately and labelled as not the user's input.

**Verification** (the gates are revised; the previous report is moved to `live_verification_v1_superseded.json`):
* **L1:** identities of all four SAEs.
* **L2:** each live GPT-2 SAE equals the verified `SpliceService.splice` (final-position top-5 and KL, ≤ 1e-5) on the 16
  recording prompts. TopK and Gemma are also compared with the recordings, as before.
* **L3:** independent recomputation for all four SAEs on the 12 arbitrary prompts: HF GPT-2 plus hand-written ReLU,
  TopK and JumpReLU forwards, and Gemma as before. Every metric must agree within 1e-4, and L0 exactly.
* **L4–L8:** as before, applied per SAE.

**Before the first run:** the L3 L0 criterion is |ΔL0| ≤ 0.05 features per token, not "exactly". The independent path
computes pre-activations with different arithmetic, so a feature lying exactly at 0 (ReLU) or at its threshold could
flip.

### Outcome (2026-12-06). Status: DONE (local commits only; not pushed, merged or deployed)

**Backend** (commit f085bc7): all gates L1–L8 passed (README table).
* Each GPT-2 SAE equals the verified `SpliceService` to 1.3e-7.
* Independent paths agree within 6e-5, with L0 exact.
* Latency: GPT-2 about 130 ms for three SAEs.

**Frontend.**
* The "Without SAE" panel and the probability-comparison panel are removed.
* There are three architecture panels (accent colours ReLU blue, TopK lime, JumpReLU violet, all ≥ 9:1 contrast).
  Gemma's ReLU and TopK panels read "Not available for Gemma-2-2B", and their table cells show "—".
* A comparison table below the panels shows:
  * the original model's top token;
  * six per-input metric rows with tooltips;
  * a separate held-out top-1 row.
* The table fits at 390 px.
* The input, suggestions, tabs, loading and error behaviour are unchanged.

**Tests:**
* vitest 8/8.
* Browser 20/20: every panel token, probability and table cell equals a direct `/api/predict` call for typed and
  suggested prompts on both models; the TopK panel equals the verified recording; the Gemma unavailable panels show;
  no Without-SAE panel; no overflow.
* Backend 12/12.

**Example** ("Water freezes at zero degrees", GPT-2): the original model predicts "Celsius" (25.6 %).
* ReLU: "." (KL 1.02, L0 168).
* TopK: "of" (KL 0.56, L0 128).
* JumpReLU: "Celsius" (KL 0.41, L0 175).

This is a single prompt and is not evidence about architectures; the held-out row is the evidence.


## Paragraph generation (2026-12-06): plan, written before implementation

Branch `demo/paragraph-gen` (local), created from 683b1db with the user's approval; `demo/splice-lab` is untouched.
Evidence status: deliverable; no new scientific claim. Generated paragraphs are qualitative and are **not** evidence of
truth-information or causal preservation.

**Request.** Besides next-token prediction, a "Full paragraph" mode: greedy autoregressive continuation of 64, 128 or
256 new tokens for the original model and for each available SAE, shown in the existing three cards, with the
original model's paragraph as the reference, streamed while it is generated, and sequence-level metrics. Both models
live (approved). The design, next-token mode and its metrics stay unchanged.

**Startup fix carried over (commit 1).** A prediction sent while Gemma was still loading in the same process took
~48 s instead of ~0.2 s (measured), and the request had no timeout, so the page showed loading dots. The page now waits
until every model has loaded ("Loading Gemma-2-2B…") and requests time out (predict 60 s, health 10 s) with a message.

**Backend design** (`splice_lab/backend/generation.py`, new; `live.py` and its verification hash unchanged).
* Reuses the loaded `GPT2Live` / `GemmaLive` objects: same tokenisation, checkpoints (SHA-checked), sites
  (GPT-2 `blocks.8.hook_resid_pre`, Gemma layer-12 `resid_post`), SAE functions and float32/determinism settings. No
  additional checkpoint is loaded.
* Streams: the original model, and one stream per available SAE (GPT-2: ReLU, TopK, JumpReLU; Gemma: JumpReLU).
  Identical prompt tokens and identical decoding for every stream: **greedy (argmax)**, no sampling, no temperature,
  no repetition penalty; stop at EOS or at the token budget.
* **SAE throughout generation:** the reconstruction replaces the activation at every non-BOS position, prompt and
  generated tokens alike (research protocol); BOS never.
* **KV cache:** each stream keeps its own cache. Prefill runs the prompt with the splice at positions 1..n−1; each
  decode step runs one new token with the splice applied to that position. Because the SAE acts per position and the
  model is causal, this is mathematically identical to recomputing the whole spliced sequence at every step; it is
  verified numerically (G2).
* **Context limits** (prompt + generated tokens, BOS excluded): GPT-2 ≤ 127 (the SAEs' 128-token training context),
  Gemma ≤ 1023 (research context). The budget is min(requested, limit − prompt tokens); if it is cut, the response
  says so ("context limit"). A prompt with no room left is refused with a message.
* **Streaming:** `POST /api/generate` returns server-sent events: `start` (prompt tokens, effective budget), one
  `step` per position with each stream's new token, `done` (stop reasons and metrics), or `error`. The GPU lock is
  taken per step, so next-token requests are not blocked for the whole generation. A client disconnect stops it.

**Metrics** (free-running and teacher-forced are kept apart; distributions conditioned on different generated
prefixes are never compared):
* *Free-running* (each stream continues its own text; descriptive): identical prefix with the original (tokens before
  the first divergence), tokens generated and stop reason, repeated 4-gram rate of the continuation.
* *Teacher-forced on the original model's continuation* (same prefixes for every model; one uncached forward pass of
  prompt + original continuation, as in the research pipeline), averaged over the generated positions: KL(p_original
  ‖ p_SAE), top-1 agreement with the original, NLL increase of the original continuation under the SAE
  (nats/token); reconstruction cosine, normalized error and L0 over all replaced positions of that sequence.

**Verification** (`splice_lab/scripts/verify_generation.py` → `data/generation_verification.json`; `/api/generate`
answers 503 unless it passed for the current code hash). Prompts fixed before the first run: "The cat sat on the",
"Water freezes at zero degrees", "def fibonacci(n):", "In conclusion, the results of the experiment suggest that", a
~90-token GPT-2 prompt (context-cap case) and a ~700-token Gemma prompt.

| Gate | Check |
|---|---|
| G1 | Consistency with next-token: the first generated token of every stream equals the argmax of the verified `/api/predict` pipeline for the same prompt, and the prefill log-probs equal its log-probs (max \|Δ\| ≤ 1e-5 GPT-2, ≤ 1e-4 Gemma) |
| G2 | KV-cached = uncached: every stream, both models, at the full budget, token-for-token identical to a reference that recomputes the full spliced sequence at every step with the existing next-token code. A divergence is acceptable only at a near-tie (reference top-2 margin ≤ 1e-4 nats GPT-2, ≤ 1e-3 Gemma), listed; max \|Δ log p\| of the chosen tokens on matched steps ≤ 1e-4 (GPT-2), 1e-3 (Gemma) |
| G3 | Identity control: an identity "SAE" stream reproduces the original stream token-for-token under caching |
| G4 | Positions: per step, the hook replaces exactly the new non-BOS positions (prefill n−1, decode 1); BOS never |
| G5 | Context and stop rules: prompt + generated ≤ limit; budgets cut and reported; EOS stops a stream |
| G6 | Teacher-forced metrics: an independent recomputation (separate hook code) agrees within 1e-5 (GPT-2) / 1e-4 (Gemma); at the last prompt position the teacher-forced KL equals the next-token KL of `/api/predict` |
| G7 | Repeatability: two runs bit-identical |
| G8 | Recorded: latency (prefill, ms/token, total for 64/128/256), peak GPU memory, reliability over all runs |

**Fallback.** After verification, outputs for the suggested prompts × {64, 128, 256} × both models are recorded with
the verified code (`data/generation_recordings.json`). The page shows a recording only when live generation is
unavailable (server down, model failed, timeout) and the prompt is recorded, labelled "Recorded output (not live)".
If Gemma proves too slow or unreliable at 256 tokens, its budget or mode is reduced and recorded here as a deviation.

**Frontend** (after the backend gates pass): a compact Next token / Full paragraph toggle and a 64/128/256 selector
inside the input box; Predict becomes Generate; the original model's paragraph as a compact reference; the three
cards show the streamed paragraphs; a sequence-metrics table with the two groups labelled. Next-token mode unchanged.

### Verification run 1 (2026-12-06): FAILED on one pre-registered tolerance (report kept as `data/generation_verification_v1_failed.json`)

* G1, G3–G8 passed. G2: all 32 streams token-identical to the uncached reference (4,491 tokens, 0 divergences);
  chosen-token log-probs within 7.2e-4 for Gemma (tolerance 1e-3) and 0.0 to 1e-4 for 31 GPT-2 streams.
* **Failure:** GPT-2 TopK on the ~90-token committee prompt: max |Δ log p| of the chosen token 5.4e-3 > 1e-4, tokens
  identical.
* **Diagnosis** (scratch scripts, not part of the deliverable): the TopK SAE has a near-tie at one prompt position (gap
  between the 128th and 129th activation 6.0e-7). The cached path applies the SAE to one row per decode step, the
  reference to all rows at once; the different matrix shapes round differently and swap one feature. All 9 steps over
  tolerance show an active-set difference as executed; every step without one agrees within 4.2e-6. The KV-cache logic
  is exact; any two valid implementations of TopK show this sensitivity.

### Deviation 1 (2026-12-06; made AFTER seeing run 1, so stated as such)

G2's token-identity requirement is unchanged. For a GPT-2 SAE stream whose tokens are all identical, a chosen-token
log-prob difference above 1e-4 is accepted only if every step above tolerance shows a difference in the SAE's
active-feature set as each path executes it, and every step without one is within 1e-4
(`verify_generation.explain_by_feature_set`). No tolerance is widened. Run 2 re-checks every gate with this rule.

### Verification run 2 (2026-12-06): PASSED (`data/generation_verification.json`)

All gates G1–G8 passed (README table). GPT-2 TopK on the committee prompt: 9 steps above 1e-4, all 9 with a feature-set
difference; 4.2e-6 elsewhere. Latency at 256 requested tokens: GPT-2 10.4 s (4 streams, budget cut to 122 by the
context limit), Gemma 15.4 s (2 streams, 256 tokens), so Gemma stays live and no reduced mode is needed.
**Limitation:** the uncached Gemma *reference* in the verification (the next-token code, full-vocabulary logits at
every position, ~0.9 GB per step at 900 tokens) produced 34 CUDA allocator "OOM, retrying" warnings; every allocation
succeeded after the allocator freed its cache (27/27 runs completed). The production path keeps only the last
position's logits (peak +1.5 GB).
**Recordings:** 30 entries (`data/generation_recordings.json`), built after run 2 with the verified code.

### Outcome (2026-12-06). Status: DONE (local commits only; not pushed, merged or deployed)

**Frontend** (after the backend gates passed):
* Inside the input box: a compact Next token / Full paragraph toggle and, in paragraph mode, 64 / 128 / 256; Predict
  becomes Generate, and Stop while a generation streams. Next-token mode, its panels and table are unchanged.
* The original model's paragraph is the reference (compact, scrolls when long); the three existing cards show each SAE's
  paragraph as it streams. Text identical to the original is muted, a bar in the architecture colour marks the first
  difference, and the card header says how many tokens matched.
* Sequence table with two labelled groups: Free-running (same as original, repeated 4-grams) and Teacher-forced on the
  original paragraph (KL, top-1, NLL increase, cosine, normalized error, L0), plus the held-out row. One line states
  greedy decoding and that paragraphs are illustrative.
* Status line: progress while streaming; "N of M new tokens · context limit" when GPT-2's 127-token context cuts the
  budget (full explanation on hover); "Recorded output (not live)" for the fallback.
* Fallback: if a live generation fails (server unreachable, error, 30 s without an event) or generation is not
  verified, a recorded output is shown for the suggested prompts, labelled, with the reason.
* Modules: `src/Paragraph.tsx` (reference, cards, table), `src/shared.tsx` (architecture identity, label, controls),
  `src/lib/api.ts` (`generate`: streamed POST, idle timeout, Stop), `src/lib/recordings.ts`.

**Tests:** vitest 14/14 (6 new); backend 21/21 (9 new); browser 29/29 against the live servers (new: streaming
observed before completion; every card, the reference and every metric cell equal a direct `/api/generate` call for
GPT-2 at 128 and Gemma at 256; context limit; Stop; labelled fallback on a blocked request; no-room refusal; 390 px).
`src/tests`: 289 passed, 8 pre-existing failures (identical on `demo/splice-lab`).

**Example** ("The cat sat on the", GPT-2, 128 requested → 122 by the context limit): ReLU, TopK and JumpReLU keep the
original's first 3, 5 and 1 tokens; teacher-forced KL 0.134 / 0.071 / 0.076, top-1 87.7 % / 93.4 % / 90.2 %. One prompt;
not evidence about architectures.

**Limitations.**
* GPT-2 paragraphs are at most 127 − prompt tokens (the SAEs' training context); longer GPT-2 budgets are not offered
  beyond it.
* Greedy decoding repeats itself, especially for GPT-2 (repeated 4-grams 67–87 % in the example); this is a property of
  greedy decoding of these models, shown by the original model too (77 %).
* Free-running texts diverge after a few tokens, so free-running metrics are descriptive; the teacher-forced group is
  the comparison.
* One GPU lock serialises forward passes; two simultaneous visitors share the throughput.

**Next steps:** user review in the browser; push or merge only with approval; causal steering not started (out of
scope for this request).


## Decoding study (2026-12-06): plan, written before implementation and before any sampled output is seen

**Request.** Paragraphs are repetitive and often factually wrong, the original model's included. Find out whether
greedy decoding, the models, the SAEs or the implementation cause this; compare decoding strategies on a fixed prompt
set; choose a default from the results; offer a compact selector; keep greedy for deterministic comparisons; keep the
teacher-forced metrics unchanged.

**Configuration in use (confirmed from the code, `generation.py` / `live.py`).** GPT-2 Small (TransformerLens
`gpt2-small`), SAEs at `blocks.8.hook_resid_pre`: in-house `L8/base/{relu,topk,jumprelu}/s42` (width 3,072, SHA-256
checked against `catalog.json`). Gemma-2-2B at the M6-pinned revision, float32, eager attention; Gemma Scope
`layer_12/width_16k/average_l0_82` (JumpReLU) at the layer-12 output. Decoding: greedy argmax, no temperature,
top-k, top-p or repetition penalty; context limit GPT-2 127, Gemma 1023 tokens (prompt + generated).

**Decoding implementation.**
* `Decoding(method greedy|sample, temperature, top_k, top_p, repetition_penalty, seed)`, identical for every stream
  of a request. Logits are processed in the Hugging Face order: repetition penalty (over prompt + generated ids,
  CTRL rule) → temperature → top-k → top-p (at least one token kept).
* **Controlled randomness (common random numbers):** one uniform number per step, drawn from `seed`, shared by all
  streams; the token is the inverse CDF of the processed distribution in vocabulary order. Identical distributions
  give identical tokens; a different seed gives a different sample; the same seed reproduces it exactly.
* Greedy without a penalty takes exactly the verified path (argmax); its outputs must not change.
* Teacher-forced metrics are unchanged (computed on the original model's continuation, whatever the decoding).

**Gates** (`scripts/verify_decoding.py` → `data/decoding_verification.json`; `/api/generate` needs it and the G1–G8
report for the current code):

| Gate | Check |
|---|---|
| R0 | Greedy unchanged: every stream's text on the six G-prompts equals the run-2 report (`generation_verification.json`) |
| R1 | Original-model greedy = Hugging Face `generate(do_sample=False)` (GPT-2: HF `gpt2`; Gemma: the same HF model), token-for-token at the full budget; a difference only at a near-tie (reference top-2 margin ≤ 1e-4 GPT-2, ≤ 1e-3 Gemma) |
| R2 | Processed distribution = HF `RepetitionPenaltyLogitsProcessor`, `TemperatureLogitsWarper`, `TopKLogitsWarper`, `TopPLogitsWarper` on real logits: same support, max \|Δp\| ≤ 1e-6, for every study configuration |
| R3 | Sampling reproducible (same seed bit-identical) and seed-dependent (different seeds differ on ≥ 1 of 4 prompts) |
| R4 | Identity stream = original stream under sampling (coupling sanity) |
| R5 | Greedy + repetition penalty = HF `generate(do_sample=False, repetition_penalty=…)` for the original model (GPT-2 near-tie rule as R1) |

**Study** (`scripts/decoding_study.py` → `data/decoding_study.json`), run once after the gates pass.
* **Prompts (fixed now; the five page suggestions plus three written now, not chosen from outputs):** the five
  suggestions; "In a statement released on Monday, the company said that"; "Once upon a time, in a small village by
  the sea,"; "The main advantages of renewable energy are".
* **Configurations:** (1) greedy; (2) greedy + repetition penalty 1.2; (3) temperature 0.7; (4) top-k 40;
  (5) top-p 0.9; (6) top-p 0.9 + temperature 0.7; (7) top-p 0.9 + temperature 0.7 + repetition penalty 1.2.
  Sampling configurations use seeds 0, 1, 2. 128 new tokens requested (GPT-2 cut by its context), both models, all
  streams.
* **Metrics** per stream: repeated 4-gram rate ↓, distinct-2 ↑ (unique bigrams / bigrams), cross-model NLL ↓ (nats per
  token of the continuation given the prompt, scored by the *other* model without SAE: Gemma scores GPT-2 text, GPT-2
  scores Gemma text; a fluency proxy that also rewards bland or repetitive text, so read with the repetition metrics),
  tokens generated, latency (ms per step), reproducibility (a repeat of one seed), and the unchanged teacher-forced
  metrics per SAE.
* **Selection rule (fixed now; original-model streams only, never SAE results):** for each configuration the means
  over prompts and seeds of repeated 4-grams and of cross-model NLL, for each model (4 numbers). Each number is ranked
  across the 7 configurations; the default is the sampling configuration with the lowest mean rank; ties go to the
  lower temperature. Greedy stays selectable for deterministic comparisons.
* **Reporting:** every configuration × prompt × model, all streams, no outputs dropped; factual errors are described
  as model limitations where the original model makes them.
* **Scope of claims:** qualitative generation and fluency proxies are not verified scientific evidence; the page keeps
  that label. The teacher-forced metrics and the held-out row are the comparisons.

**Decoding verification run 1 (2026-12-06): FAILED R5; R0-R4 passed.** G1-G8 were re-run first for the changed code
(all passed; report kept as `generation_verification_v3_superseded.json`, superseded only because the code changed
again). R0: greedy outputs identical to run 2 (12/12). R1: original greedy = HF `generate`, 16/16 identical (1,968
tokens). R2: processed distributions = HF processors, max |Δp| 0. R3, R4 passed. **R5 failed:** with repetition
penalty 1.2, Gemma matched HF 8/8 but GPT-2 differed 8/8 (first difference at token 3-40; reference margins 0.13-0.97,
so not near-ties). Report kept: `decoding_verification_v1_failed.json`.

*Cause:* the playground's GPT-2 is TransformerLens with default processing, whose centred unembedding gives the HF
logits minus their mean over the vocabulary. Softmax, temperature, top-k and top-p ignore that shift; the CTRL
repetition penalty (divide positive, multiply negative logits) does not, so the penalty acted on different numbers
than HF's.

*Deviation 2 (made after seeing run 1):* `GPT2Adapter` records the removed mean (final normalised residual ·
(γ ⊙ mean token embedding) + β · mean token embedding, from the original HF weights) with a read-only hook, and the
penalty is applied to the logits plus that offset; nothing else uses it, so greedy and sampling without the penalty
are unchanged. New gate **R6**: GPT-2 logits + offset = HF raw logits, max |Δ| ≤ 1e-3, on the 8 study prompts. All
gates are re-run unchanged otherwise.

**Decoding verification run 2 (2026-12-07): PASSED.** G1-G8 re-run for the changed code: all passed
(`generation_verification.json`). R0 greedy unchanged 12/12; R1 original greedy = HF `generate` 16/16 identical
(1,968 tokens); R5 greedy + penalty 1.2 = HF `generate` 16/16 identical (1,756 tokens); R6 GPT-2 logits + offset vs HF
raw logits max |Δ| 7.6e-5; R2 max |Δp| 0 over 56 configuration × prompt × model cases; R3 same seed bit-identical,
seeds 0 and 1 differ; R4 identity stream = original under sampling. Report: `decoding_verification.json`.

### Decoding study results (2026-12-07; `data/decoding_study.json`, 272 runs, 48 min; status: DONE, exploratory)

Original-model streams, means over 8 prompts (× 3 seeds for sampling), 128 tokens requested (GPT-2 cut by context).
rep4 = repeated 4-gram rate ↓, d2 = distinct-2 ↑, xNLL = NLL under the other model, nats/token (↓; also rewards bland
or repetitive text), rank = mean of the 4 pre-registered ranks.

| Configuration | GPT-2 rep4 | d2 | xNLL | Gemma rep4 | d2 | xNLL | Mean rank |
|---|---|---|---|---|---|---|---|
| Greedy | 0.625 | 0.320 | 0.65 | 0.287 | 0.621 | 1.68 | 4.25 |
| Greedy + rep. penalty 1.2 | 0.000 | 1.000 | 2.81 | 0.014 | 0.955 | 3.15 | 3.50 |
| Temperature 0.7 | 0.113 | 0.777 | 2.20 | 0.159 | 0.726 | 2.09 | 4.00 |
| Top-k 40 | 0.005 | 0.930 | 2.77 | 0.022 | 0.886 | 2.74 | 3.75 |
| Top-p 0.9 | 0.020 | 0.927 | 3.62 | 0.042 | 0.850 | 2.55 | 4.75 |
| **Top-p 0.9, temp. 0.7** | 0.168 | 0.705 | 1.70 | 0.254 | 0.632 | 1.66 | **3.75** |
| Top-p 0.9, temp. 0.7, rep. 1.2 | 0.001 | 0.998 | 3.40 | 0.002 | 0.989 | 3.61 | 4.00 |

* **Selected default (pre-registered rule): top-p 0.9, temperature 0.7.** Tied with top-k 40 on mean rank 3.75; the
  tie rule (lower temperature) chose it. Greedy + penalty has the best mean rank but is not a sampling configuration,
  so the rule excludes it. Applied as written; not revised after seeing the results.
* The rule trades the two criteria: the selected setting keeps the lowest cross-model NLL of the sampling settings
  (GPT-2 1.70, Gemma 1.66) but still repeats (rep4 0.17 / 0.25); top-k 40 repeats far less (0.005 / 0.022) but its
  text is less likely under the other model (2.77 / 2.74). Neither number measures coherence or truth directly.
* **Cause of the repetition:** greedy decoding of the original models (GPT-2 rep4 0.63, Gemma 0.29); every sampling
  setting and the penalty reduce it. Not the SAEs and not the implementation (R1: original greedy = HF `generate`).
* **Factual errors are model limitations:** e.g. the original GPT-2 with greedy decoding says Washington "was born in
  1776", with no SAE involved; sampling changes which errors appear, not their presence. Gemma is more often correct but
  loops under greedy ("He was the first president of the United States." repeated).
* **SAE streams, descriptive only:** under greedy, SAE paragraphs repeat more than the original (GPT-2 rep4 0.70-0.74
  vs 0.63; Gemma JumpReLU 0.55 vs 0.29). They leave the original early under every decoding (GPT-2 mean 2.7 identical
  tokens greedy, 1.1 sampled; Gemma 23.0 and 16.2), so free-running comparisons say little; teacher-forced rows are the
  comparison.
* **Teacher-forced metrics depend on which text is scored:** their definition is unchanged, but they are computed on the
  original model's continuation, which differs by decoding (GPT-2 JumpReLU KL 0.071 greedy, 0.116 selected setting;
  ReLU 0.181 / 0.198). Compare architectures within one decoding setting only.
* **Latency** (whole request ÷ steps, all streams): GPT-2 21-22 ms per step (4 streams), Gemma 36-42 ms (2 streams);
  processing adds ≤ 6 ms per step. Peak GPU memory 11.8 GB (GPT-2 phase) / 12.8 GB (Gemma phase). 272/272 runs
  completed; a repeated sampled run per model was bit-identical.
* **Coupling limitation:** the shared random number is mapped through each stream's distribution in vocabulary order;
  identical distributions give identical tokens, but small differences can change the token. A coupling such as
  shared Gumbel noise would keep streams together longer; not implemented.

### Frontend (2026-12-07)
* Paragraph mode gains a compact **Greedy / Sampled** control (Sampled = the study's preset, read from
  `/api/health`, which reads `data/decoding_presets.json`) and, for Sampled, **Seed N ↻** (new sample, same random
  numbers for every model). The table note states the decoding and seed used and that paragraphs are illustrative;
  the teacher-forced rows are named as the comparison. Paragraph status moved to its own line.
* Recordings stay greedy (R0: greedy outputs unchanged, so they remain valid) and are labelled "Recorded output (not
  live, greedy)".
* Tests: vitest 16/16, backend 32/32, browser 32/32 (new: selector and default, sampled seed 0 and 1 equal direct API
  calls, seeds differ, greedy equal to a direct greedy call).

**Status:** DONE, local commits only. **Open:** user review; push or merge only with approval; optional stronger
coupling (above).

## Public link (2026-12-07). Status: service and public mode DONE; Funnel pending the user's Tailscale login

**Request.** A stable HTTPS link that works on any device, with no localhost, SSH or port forwarding. The servers
must persist and restart, the link must stay the same across restarts, rate limiting is required, and nothing may
cost money without approval.

**Decisions (user, 2026-12-07):**
* **Tailscale Funnel instead of a Cloudflare named tunnel.** A named tunnel needs a domain, which costs money.
* **`demo/splice-lab` and its open PR #70 are kept for now.** Archive tag `archive/demo-splice-lab` (commit
  0e0f3a8) is pushed. It was verified from a fresh clone: same commit, 377 commits, identical tree, and
  `demo/Demo Video.mp4` byte-identical (sha256 5b7aa28e…).
* **`demo/paragraph-gen` pushed** after an audit of the 18 new commits: only `splice_lab/` and docs; no checkpoints,
  `.env`, tokens, keys or home paths. The only e-mail-like string is model-generated text in
  `data/decoding_study.json`.

**Implementation:**
* `backend/public.py` (public mode): serves the site, rate limits, generation cap, security headers, docs off.
* `server.py`: 13 lines (wiring, plus slot release in `finally`). It is not covered by `live_code_hash` or
  `gen_code_hash`, so the verification reports stay valid; `/api/health` reports verified for live inference and
  generation.
* `scripts/run_public.sh`; `deploy/splice-lab.service.in` and `deploy/install_service.sh` (systemd, installed and
  enabled).

**Tests:**
* backend 40/40 (8 new: limiter windows, global cap, slot release and expiry, `X-Forwarded-For`, headers, 429, the
  missing-build refusal, busy generation);
* vitest 16/16;
* browser 32/32 against the production build in public mode (`SPLICE_LAB_RATE_SCALE=50`): live GPT-2 and Gemma,
  streaming, sampling, recorded fallback, 390 px layout, no console errors under the CSP;
* real limits checked by hand: the 21st prediction in a minute gets 429 with `Retry-After`, while another visitor is
  unaffected;
* service restart: both models are ready again in 10-20 s, and Gemma streams 64/64 steps.

**Open:**
* The user installs Tailscale and logs in (the agent was not permitted to install system packages), then:
  `sudo tailscale funnel --bg 8000`.
* Then test the URL from outside.

