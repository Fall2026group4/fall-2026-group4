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

