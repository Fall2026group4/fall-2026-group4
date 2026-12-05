# SAE Faithfulness: interactive demonstration, backend and research-PDF plan

**Date:** 2026-12-05. **Status:** PLANNING ONLY. Nothing has been implemented, installed, trained, committed or deployed.
This file is the only file created by this planning task. It is untracked.

**Status tags used throughout:**

| Tag | Meaning |
|---|---|
| **[VERIFIED]** | A committed research result. The number was read from the result file or manuscript table named next to it. |
| **[CODE EXISTS]** | The computation exists in the research code but is not yet wired into a demo backend. |
| **[NEW]** | Proposed functionality that needs new implementation. |
| **[NEEDS VALIDATION]** | New functionality whose scientific validity must be shown before display (Section 9 gate). |

**Paths.**
* Research repository paths are relative to `~/sae-project/fall-2026-group4/`, branch `sae-research`.
  The final-week merges are on `origin/main`, through PR #61.
* The authoritative manuscript is the recovered 44-page build in the `paper-recovery` worktree, branch
  `paper/manuscript-recovery`: `research_paper/Latex/main.tex`, `sections/`, `tables/`.
  "§5.1" below means Results, Finding 1.

---

## 1. Executive summary of the research

**Problem.** SAEs are used to interpret LLM activations on the assumption that the reconstruction x̂ can stand in for
the activation x. SAEs are trained and ranked on reconstruction error and sparsity, but task-relevant distinctions can
sit in low-variance directions that these averages ignore.

**Central question (manuscript §1).** Does accurately reconstructing activations preserve the information, behaviour
and causal mechanisms the model uses? Faithfulness is split into four separately measured properties:

1. **Reconstruction:** EV/NMSE, L0 on OWT.
2. **Information preservation:** frozen and re-fitted readers on GoT cities and RepE-LM persona, with noise and PCA
   references.
3. **Behavioural preservation:** splice x̂ into the forward pass; measure ΔCE, KL and top-1 against identity,
   norm-matched random-error and mean-ablation controls.
4. **Causal preservation:** for a located persona-instruction effect, how much of it the reconstructed difference
   carries.

**Research questions.**

| RQ | Question |
|---|---|
| RQ1 | Does reconstruction error predict behavioural damage and information loss? |
| RQ2 | How much task information survives, and does the answer depend on the reader and the baseline? |
| RQ3 | How much of a causal effect does the reconstruction carry, and does this vary by site? |
| RQ4 | Do better-trained SAEs (more data, width, behaviour- or truth-targeted objectives) improve all four properties? |

**Scope.**

* **GPT-2 Small** (12 layers, d = 768, `blocks.L.hook_resid_pre`):
  * 108 in-house base SAEs: ReLU / TopK / JumpReLU, width 3,072, target L0 128, 3 seeds, 101,600 OWT training tokens.
  * 39 data-scaled R2 SAEs at L1/8/11: 12,288 latents, about 100M tokens, including the width ablation and a
    frozen-random-decoder baseline.
  * Public `gpt2-small-res-jb` SAEs.
  * Fine-tunes: Method A (truth-statement reconstruction), OWT-only control, output-KL, R4 KL at fixed L0, and the
    TSP truth-subspace penalty.
* **Gemma-2-2B** (26 layers, d = 2,304, output of each layer):
  * Gemma Scope JumpReLU SAEs: canonical 16k at L5/12/19, plus 36 SAEs across width and L0.

**One-sentence answer (manuscript abstract and §8).** Reconstruction quality is necessary but not sufficient evidence
of faithfulness:
* it predicts behavioural damage, within a layer and across depth;
* it does not robustly predict truth-information loss;
* information verdicts depend on the reader and on the PCA constraint;
* causal preservation is near-complete early and about two-thirds late;
* scaling improves reconstruction and behaviour without a detectable gain in truth information.

---

## 2. Strongest verified scientific conclusions

Each row gives the claim, its evidence label, the exact numbers and the sources.

### Confirmed hypotheses

**C1. SAE errors are structured: they are more harmful than random errors of equal norm.** (RQ1)

* **Evidence:** GPT-2 **[VERIFIED, validation]**; Gemma **[VERIFIED, validation]**.
* **GPT-2:** damage ratio ρ = 0.76–2.89 per run, median 1.64. The 7 runs below 1 are all at L1–3.
* **Gemma:** H-G1 supported at L5/12/19. Mean paired d = 0.041 / 0.077 / 0.099 nats, 95 % CI
  [0.036, 0.046] / [0.073, 0.082] / [0.094, 0.105]. Holds for all 36 Gemma Scope SAEs (Holm), with ratio 1.4–6.2.
* **Sources:**
  * §5.1; `tables/t_m6.tex`
  * `results/openwebtext/spliced_evaluation/per_run.csv`
  * `results/gemma2_pile/gemma_scope_splicing/`
  * `results/gemma2_pile/r3_gemma_scope_ladder/`
* **Code:** `scripts/shared/spliced_reconstruction_evaluation.py` (`noise_like_error`);
  `src/evaluation/pile_splicing.py` (`norm_matched_random_error`).

**C2. Within a layer, reconstruction error predicts behavioural damage but not truth loss.** (RQ1)

* **Evidence:** **[VERIFIED, validation]**.
* **Behaviour:** β = 0.165 per log-NMSE, Holm p = 0.0008, per-layer Spearman 0.80–0.97 from L3.
* **Truth:** the GoT frozen gap passes formally (Holm p = 0.044) but vanishes without architecture fixed effects
  (p = 0.89).
* **Sources:** §5.1; `tables/t_m0.tex`; `results/shared/m0_within_layer_reanalysis/within_layer_regressions.csv`.

**C3. Reconstruction and splice damage both degrade with depth.** (RQ1)

* **Evidence:** EV **[VERIFIED, test]**; ΔCE **[VERIFIED, validation]**.
* **EV:** 0.88–0.95 at L0–2, falling to 0.757 (ReLU) and 0.815 (TopK, JumpReLU) at L11.
* **ΔCE:** 0.009–0.026 nats at L1, rising to 0.213–0.358 at L11.
* **Sources:**
  * `tables/t_reconstruction.tex`, `tables/t_splice.tex`
  * `results/openwebtext/reconstruction_evaluation/uninterrupted_protocol/all_layers_summary.csv`
  * `results/openwebtext/spliced_evaluation/summary.csv`

**C4. Frozen readers exaggerate truth loss; re-fitted readers show a smaller but real loss.** (RQ2)

* **Evidence:** **[VERIFIED, validation]**.
* **Frozen logistic gap:** 0.28–0.29, against 0.25–0.26 under norm-matched noise.
* **Re-fitted gap:** 0.07–0.12. No cell meets the 0.02 "preserved" tolerance.
* **Label-aligned share:** 33–50 % of the frozen drop is label-aligned SAE error at L6–11 (sensitivity analysis S5).
* **Sources:** §5.2; `tables/t_m2.tex`; `results/shared/m2_four_level_faithfulness/`;
  `results/shared/audit_sensitivity/`.

**C5. The SAE-versus-PCA verdict depends on the matching constraint.** (RQ2)

* **Evidence:** **[VERIFIED]**. Validation, plus a test pass on rows exposed before.
* **Equal OWT error** (PCA k = 298–519): the SAE is worse in 13/20 cells and never better.
* **k = 128:** 0/20 cells worse, confirmed on test. An SAE advantage is confirmed in 1/3 cells (L11 R2 ReLU, −0.056).
* **Task-level k:** advantage confirmed in 4/8 cells.
* **Sources:** §5.2; `tables/t_pcacm.tex`; `results/shared/pca_capacity_matched/`;
  `results/shared/pca_capacity_matched_test_protocol/`.

**C6. Causal preservation is site-dependent.** (RQ3)

* **Evidence:** **[VERIFIED, validation]**.
* **Preserved share:** T_rec/T_full = 0.93–0.97 at the L1 persona slot, but 0.62–0.68 at the L8 and L11 final token.
* **Low-rank reference:** a rank-4 supervised subspace carries 0.91 at L8.
* **Sources:**
  * §5.3; `tables/t_m4.tex`, `tables/t_r5.tex`
  * `results/repe/sae_patch_decomposition/architecture_summary.csv`
  * `results/repe/r5_causal_subspace_skyline/`

**C7. Higher EV does not imply higher causal preservation.** (RQ3)

* **Evidence:** **[VERIFIED, validation]**.
* **Example:** at L11, TopK EV 0.815 > ReLU 0.757, but TopK preservation is 0.620 < ReLU 0.677.
* **Caveat:** sparsity is matched on OWT only, so this shows that the two can disagree, not which architecture is
  better.
* **Sources:** `tables/t_m4.tex`, `tables/t_reconstruction.tex`.

**C8. Data and width scaling improve reconstruction and behaviour on held-out data.** (RQ4)

* **Evidence:** **[VERIFIED, confirmed test]**.
* **Ranges:** NMSE −31 to −74 %; spliced ΔCE −35 to −79 %.
* **TopK at L8:** NMSE 0.160 → 0.094, ΔCE 0.133 → 0.062.
* **TopK at L11:** NMSE 0.185 → 0.111, ΔCE 0.204 → 0.096.
* **Sources:** §5.4; `tables/t_m5.tex`; `results/shared/m5_confirmatory_test/comparisons.csv`.

**C9. Scaling did not produce a detectable gain in truth information.** (RQ4)

* **Evidence:** **[VERIFIED, confirmed test]**. This is an absence of evidence, within MDE 0.05–0.09 AUROC.
* **GoT re-fit gap:** L8 0.061 → 0.056 and L11 0.101 → 0.078, both "no clear change".
* **Source:** `tables/t_m5.tex`.

**C10. The persona pair-direction cosine improves with scaling.** (RQ4)

* **Evidence:** **[VERIFIED, confirmed test]**. Robust to statement sampling.
* **Result:** improves in 9/9 cells, by +0.035 to +0.141. Example: L1 TopK 0.340 → 0.476.
* **Sources:** `tables/t_h1test.tex`; `results/repe/repe_lm_test_evaluation/`.

**C11. The behaviour-targeted R4 KL fine-tune is a trade-off.** (RQ4)

* **Evidence:** **[VERIFIED]**. Confirmed test for ΔCE; validation for the causal result.
* **Behaviour:** ΔCE −16 to −17 %. L8 0.062 → 0.051; L11 0.096 → 0.081.
* **Reconstruction:** NMSE +2 %.
* **Causal:** at L11, 0.694 → 0.671 on every seed.
* **Sources:** `tables/t_m5.tex`, `tables/t_r4.tex`; `results/openwebtext/r4_kl_finetune/`.

### Negative, fragile or inconclusive results (must be shown as such)

**N1. Method A (truth-statement reconstruction fine-tune) moves only a frozen reader.**

* **Evidence:** **[VERIFIED, validation]**.
* **What it did:**
  * The frozen-MLP truth gap fell in 5/9 cells against the base, and 4/9 cells against both base and OWT-only control.
  * 0/9 cells moved for the frozen-logistic and re-fitted readers.
  * E3 causal preservation is unchanged (0.61–0.69).
* **Sources:**
  * `tables/t_impl_summary.tex`, `tables/t_impl_readers.tex`, `tables/t_e3.tex`
  * `results/geometry_of_truth/multilayer_finetune/`
  * `results/repe/e3_finetuned_causal_preservation/`

**N2. The TSP truth-subspace penalty: an in-distribution gain that did not replicate.**

* **In distribution:** −0.021 AUROC [0.015, 0.026], 8/8 seeds **[VERIFIED, validation]**.
* **Fresh cities:** 0/4 cells replicate **[VERIFIED, pristine test]**.
* **Other families:** no transfer.
* **Sources:**
  * §5.4
  * `results/geometry_of_truth/truth_subspace_preservation/replication/`
  * `results/cross_model/xf_fresh_cities_test/README.md`

**N3. SAE-in-the-loop mediation is inconclusive.**

* **Evidence:** **[VERIFIED, validation; inconclusive]**.
* **Why:** a random-decoder TopK control also passes the mediation rule (retention 0.51).
* **Sources:** §5.3; `results/repe/sae_in_the_loop_mediation/`.

**N4. Architecture rankings on task metrics are not robust.**

* **Evidence:** **[VERIFIED, validation]**.
* **Why:** they are confounded by task-level L0. TopK fires exactly 128 latents on task prompts; ReLU and JumpReLU fire
  23–216.
* **Matching checks:**
  * At task-matched L0, only 1 of 4 significant differences persists.
  * Truncation to a common task-level L0 changes 13/19 orderings.
* **Sources:** `results/shared/e1_task_l0_matched_topk/`; S3 in `results/shared/audit_sensitivity/`.

**N5. Two held-out cells are fragile.**

* **Evidence:** **[VERIFIED, test]**, but fragile.
* **Cells:** HT1-C1 causal preservation at L8 (0.602 → 0.729) and HT3-C1, the persona re-fit gap.
* **Why fragile:** with statement sampling added, Holm p rises to 0.156 (S1).
* **Sources:** `tables/t_h1test.tex`; App. C, S1.

**N6. The persona loss is not persona-specific.**

* **Evidence:** **[VERIFIED, validation]**. The earlier claim is WITHDRAWN.
* **Why:** the neutral one-word control loses an equal or larger share of its information.
* **Source:** S2; `docs/results_registry.md` (D38).

**N7. The GPT-2 SAEs break down at long context.**

* **Evidence:** **[VERIFIED, validation]**.
* **Breakdown:** beyond 128 tokens, res-jb L1 L0 is 580 instead of 15, and L3 EV is −3,266.
* **Consequence:** the GPT-2 arm at 1,024 tokens was excluded.
* **Sources:** §5.1; `results/cross_model/xb_matched_splicing/`.

**N8. A failed negative control.**

* **Evidence:** **[VERIFIED, test]**.
* **Result:** test-only neutral swaps give the persona reader an AUROC of 0.561 and 0.551 at L8 and L11. The
  pre-registered floor was 0.55.
* **Source:** `tables/t_h1test.tex`.

### Post-manuscript results (in the repository registry, not in the recovered manuscript)

The 2026-11-23 results XC-1, XC-2, XC-3 and M4-G are registered in `docs/results_registry.md`.

**XC-2: Gemma GoT truth direction (causal).**
* **Evidence:** confirmed test; the cities test rows had been exposed before.
* **Result:** the mass-mean truth direction steers Gemma's true-country preference at L8/12/16/21.
* **Caveat:** this needed strengths of 2–8 × ‖Δ‖, at which random directions themselves cost 1.6–1.9 nats.
* **Contrast:** the GPT-2 analogue was null.

**XC-3: steering parity.**
* H1 and H2 met in 5/6 cells.
* H3 (retention ≥ 0.8) is INCONCLUSIVE in every testable cell.

**M4-G: Gemma patch decomposition.**
* **Evidence:** validation.
* **Preservation:** 0.96 at the L0 slot, 0.75 at the L12 final token, 0.70 at the L23 final token.

The manuscript states that "Gemma was not evaluated at the causal level". Whether these results enter the PDF is an
unresolved decision (Section 14).

---

## 3. Assessment of next-token prediction as the central demonstration

**Verdict.**
* It is the right live demonstration for the behavioural property and for the random-error control.
* It is the wrong framing if it is presented alone, because it shows only the property that reconstruction predicts
  well.
* Recommendation: keep it as the interactive core, but make it subordinate to a four-property comparison. Section 4
  gives the detail.

### Evidence-based answers

**Does comparing original and spliced next-token distributions directly reflect the behavioural methodology?** Yes,
exactly.
* Phase 0 (`spliced_reconstruction_evaluation.py`), M5, A4 and M6 all run the model twice on the same tokens.
* One pass is unmodified. In the other, `blocks.L.hook_resid_pre` is replaced at every non-BOS position.
* The metrics are KL(p_orig ‖ p_spliced) over the full 50,257-token vocabulary, ΔCE and top-1 agreement.
* A single-prompt version is the same computation with n = 1 document.

**Which experiments support it?**
* Phase 0: 108 SAEs, OWT validation **[VERIFIED]**.
* M5: OWT test pass **[VERIFIED]**.
* A4: 128-token cross-model run with per-document outputs **[VERIFIED]**.
* M6 and R3 in Gemma **[VERIFIED]**.

**Can the actual pipeline be reused?** Yes **[CODE EXISTS]**.
* `src/models/backends.py:GPT2Backend.run(ids, splices, capture)` is a model-agnostic splice API. A `GemmaBackend`
  with the same signature also exists.
* `src/evaluation/faithfulness_metrics.load_sae` loads every in-house and R2 checkpoint.
* `Splicer`, `owt_eval` and `noise_like_error` in `spliced_reconstruction_evaluation.py` define the metrics and
  controls.
* Phase 0 ran in 510 s for 108 SAEs on this machine type (an A10G) with this exact torch build (2.14.1+cu130)
  (`results/shared/spliced_evaluation/run_info.json`).

**Can it distinguish architectures?** Yes, for behaviour, at fixed layer. Per-document medians differ clearly at L8
(A4, 512 documents, seed 42):

| SAE (L8) | KL per token: mean | KL: p10–p90 | top-1 agreement: median |
|---|---|---|---|
| ReLU | 0.244 | 0.178–0.317 | 0.738 |
| TopK | 0.144 | 0.103–0.192 | 0.802 |
| JumpReLU | 0.136 | 0.102–0.174 | 0.794 |

* The JumpReLU and TopK ranges overlap almost entirely, so a single prompt cannot separate them.
* Behavioural architecture comparisons are OWT-L0-matched, so they are valid for behaviour. Task metrics are
  confounded (N4).

**Can it show training-method effects?** Yes, for behaviour, and dramatically.
* At L8, base TopK has mean KL 0.144 against 0.067 for R2 TopK (A4). The p10–p90 ranges, 0.103–0.192 and
  0.048–0.089, do not overlap.
* The R4 KL fine-tune reduces ΔCE by about 17 %. Method A barely changes behaviour (|ΔΔCE| ≤ 0.001 at L3; see
  `tables/t_impl_layer3.tex`).
* So the demo can show that a method changed behaviour. It cannot show the truth or causal effects that are the point
  of RQ4.

**Can it reveal layer dependence?** Yes, strongly. TopK median top-1 agreement (A4) is:

| Layer | Median top-1 agreement |
|---|---|
| L1 | 0.921 |
| L3 | 0.873 |
| L8 | 0.802 |
| L11 | 0.778 |

**Does it communicate representational or causal faithfulness?** No.
* Splicing measures the behavioural property only.
* C2 shows that within a layer, behaviour tracks reconstruction but truth loss does not.
* C7 and C11 show that behaviour and causal preservation can move in opposite directions.
* The demo therefore cannot stand in for RQ2 or RQ3.

**Could the audience misread token agreement as truth preservation?** Yes. This is the main risk, and the research
predicts it directly:
* R2 TopK at L8 roughly halves the KL, but the GoT re-fitted truth gap does not change on test (C9).
* An audience that sees "the predictions now agree" will over-generalise.
* The truth-preference metric on GoT statements is itself behavioural. Pair accuracy on cities statements stays at
  0.80–0.83 through L8 against 0.821 originally, and falls to 0.739 at L11 (`results/geometry_of_truth/spliced_evaluation/`).
* GPT-2 prefers the false statement in negated pairs: `neg_cities` accuracy is 0.17 even without any splice.
* A live truth-statement demo on GPT-2 would therefore mislead.

**How representative is one prompt?** Weakly.
* At L8 base TopK, per-document KL ranges 0.103–0.192 (p10–p90) over about 124 predictions per document.
* A single next-token position varies far more. Per-token values were not stored, so this cannot be quantified from
  existing files.
* Top-1 agreement of about 0.80 means roughly 1 in 5 argmax tokens flip at L8. At L1 it is about 1 in 13.
* A prompt can therefore show "no change" at L11 or "big change" at L1 by chance.
* Requirements for the demo:
  * Report the whole-prompt metrics (KL averaged over positions, teacher-forced ΔCE, top-1 rate), not just the final
    token.
  * Place them on the 512-document reference distribution.
  * Always show the norm-matched random-error control beside the SAE result.

---

## 4. Comparison of frontend concepts

**Scale:** H = high, M = medium, L = low. For "Risk of misleading interpretation", a high score means *low* risk.

| Criterion | A: next-token only | B: layer-wise explorer | C: truth probes / steering live | D: integrated | E: paired-prompt causal (extra) |
|---|---|---|---|---|---|
| Scientific relevance | M: RQ1 behaviour only | H: all four RQs | M: RQ2/3; GPT-2 GoT causal was null | **H** | H: RQ3 |
| Alignment with RQs | 1 of 4 properties | 4 of 4 | 2 of 4 | **4 of 4** (1 live, 3 verified) | 1 of 4 |
| Strength of evidence | H (C1, C3, C8) | H, if the export is refreshed | L–M: XC-2 Gemma only; strengths 2–8 × ‖Δ‖; XC-3 H3 inconclusive | **H** | M: validation; L8 effect only 0.022 nats; MDE 0.05–0.11 |
| Educational value | H, intuitive | M, tables in a browser | M | **H** | M: needs explanation |
| Interpretability for a lay audience | H | L–M | L | **H** | L |
| Backend availability | **[CODE EXISTS]** | none needed (static) | probes refitted on the fly; steering scripts exist but are not modular | **[CODE EXISTS]** plus a static export | **[CODE EXISTS]** (M4 scripts) |
| Checkpoints | all local | n/a | Gemma 9.8 GB local | all local | local |
| Compute feasibility | trivial | trivial | Gemma steering: 600 controls per test, minutes | trivial | per pair cheap; aggregate is precomputed |
| Implementation complexity | L | L (exists, stale) | H | **M** | M–H |
| Presentation effectiveness | H | L | M | **H** | L–M |
| Risk of misleading interpretation | **high risk** | low risk | **high risk** (single-statement probe scores; GPT-2 negation inversion; huge steering strengths) | **low risk**, by design | M: single pairs are noise |
| Live reliability | H | H | M | **H**, with a recorded fallback | M |

### Recommendation: Option D, "Splice Lab with a four-property card"

**One live experiment.** It is the behavioural splice, with identity and norm-matched random-error controls computed
live for the same prompt.

**Precomputed panels around it.** Every panel is labelled VERIFIED with its source:
* **Reference distribution:** where the prompt sits among 512 documents.
* **Four-property card:** for the selected layer and SAE, EV (test), behaviour (validation or test), re-fitted truth
  gap and causal share, each with its evidence label.
* **"Contrast presets":** each one-click preset reproduces one finding in which behaviour and another property
  disagree.

**Why D beats the alternatives.**

| Option | Why it is weaker |
|---|---|
| A alone | It demonstrates the one relation the paper finds does hold (reconstruction ↔ behaviour). Presented alone, it implies the opposite of the paper's conclusion. |
| B alone | It already exists as `website/#/dashboard/*`. It duplicates the PDF, has the most navigation, and has no live element. Its exported data are stale (Section 10). Its best part, a compact layer × property matrix, is absorbed into D's card. |
| C | Not live. Single-statement probe scores are meaningless (AUROC is a population metric). GPT-2 inverts truth on negated statements (`neg_cities` accuracy 0.17). The GPT-2 GoT causal test was null. Gemma steering needs strengths at which random directions themselves cost 1.6–1.9 nats. It adds real risk with little explanatory gain. Its verified numbers go into the card and the PDF instead. |
| E | Precomputed only. The M4 bars at L1/L8/L11 go into the card. A live single-pair view would show noise: the L8 effect is 0.022 nats, and a single SAE's preservation share is resolvable only to 0.05–0.11 over the whole validation set. |

---

## 5. Recommended frontend and its justification

**Design.** One page with four stacked sections, plus an optional fifth. Sections 1, 3 and 4 work without the backend.
1. **The question.** The four properties and the framework figure.
2. **Splice Lab.** Live behaviour, with controls.
3. **Four layers, four properties.** The verified card and matrix.
4. **What changed when we trained better SAEs.** Contrast presets plus the verified RQ4 table.
5. **Optional:** a cross-model note on Gemma, precomputed.

**Justification in one line per section.**

| Section | What it shows | Why it is needed |
|---|---|---|
| 2 | What "faithful behaviour" means, measured live with the research protocol | — |
| 3 | That the other three properties do not follow from behaviour | This is the paper's thesis |
| 4 | RQ4's trade-offs, as a contrast between a live behaviour change and verified unchanged truth or causal numbers | — |

**Scope limits.**
* No toy model in the presentation flow.
* No live probes or steering.
* No feature or latent browsing: the paper makes no latent-level claims (§7).

---

## 6. Evidence matrix

**Columns:** Feature | Research question | Existing methodology | Supporting evidence | Backend source | Valid
interpretation | Limitations | Verification required

| # | Feature | RQ | Existing methodology | Supporting evidence (exact) | Backend source | Valid interpretation | Limitations | Verification required |
|---|---|---|---|---|---|---|---|---|
| F1 | Live next-token distribution: original vs SAE-spliced (final position, top-k, union of top tokens) **[CODE EXISTS → NEW endpoint]** | RQ1 (behaviour) | Phase 0 / M5 splice at all non-BOS positions; KL(p‖p̂) over 50,257 tokens | Phase 0 KL per layer and architecture, e.g. L8 TopK 0.144, ReLU 0.243, JumpReLU 0.136 (`results/openwebtext/spliced_evaluation/per_run.csv`, means over 3 seeds) | `GPT2Backend.run`, `load_sae`, `Splicer.logprobs` logic | "For this prompt, replacing layer L with the SAE reconstruction changes the model's prediction by this much" | One prompt is not representative. Behaviour only. Prompts ≤ 127 tokens | G1–G9 |
| F2 | Whole-prompt behavioural metrics: mean KL over positions, teacher-forced ΔCE, top-1 rate **[NEW, same formulas]** | RQ1 | `owt_eval` masks: predictions at 1 ≤ t ≤ len−2 | Same as F1 | `owt_eval` formulas, re-implemented per request | Same quantity as the paper's metrics, for n = 1 document | n ≈ 10–127 predictions; noisy | G8, G9 |
| F3 | Norm-matched random-error control, live, same prompt **[CODE EXISTS]**; mean over n draws **[NEEDS VALIDATION]** | RQ1 (C1) | x + ‖x − x̂‖·u, u isotropic, per token | ρ median 1.64; 7 runs < 1, all at L1–3; Gemma 36/36 SAEs | `noise_like_error` | "The SAE's error hurts more, or less, than a random error of the same size" | At L1–3 ρ can be < 1 (e.g. L2 JumpReLU 0.76–0.88). A single draw is noisy, so use n draws | G10, G11 |
| F4 | Identity control (KL must be 0) **[CODE EXISTS]** | Validity | Identity splice in Phase 0 and M6 gates | M6: identity and repeat-pass KL exactly 0.0; Phase-0 determinism check < 1e-5 | `Splicer`, `pipeline_checks.csv` | The hook is correct; differences are caused by the SAE | none | G6 |
| F5 | Prompt placement on the reference distribution (p10–p50–p90 of per-document KL and top-1) **[VERIFIED data; NEW export]** | Representativeness | A4 ctx-128 per-document outputs | L8 TopK KL p10–p90 0.103–0.192; L1 TopK 0.014–0.042; L11 TopK 0.146–0.275 | Static JSON from `results/cross_model/xb_matched_splicing/a4_ctx128/runs/gpt2_owt_xm_shared_main/per_doc.csv` (committed gzipped on main, 709be82) | "Your prompt is typical or atypical for this SAE" | A4 is a 512-document OWT span, a different sample from Phase 0. Its label is validation (sensitivity) | G15 (export check) |
| F6 | Selectors: layer {1, 3, 8, 11}, architecture, training method, seed **[CODE EXISTS]** | RQ1, RQ4 | OWT-L0-matched SAEs | `docs/checkpoint_registry.csv` (all 780 rows present on disk; matched flags) | `load_sae`, registry | Behavioural comparisons are valid within a layer | Task-level L0 differs, so do not rank architectures on truth or causal metrics (N4) | G3, G4, G13 |
| F7 | Four-property card per (layer, SAE) **[VERIFIED; NEW export]** | RQ1–RQ4 | Phase 0, M2, M4, M5, R4, IMP-L, E3 | Section 7 tables | Static JSON built by an extended `website/scripts/export_data.py` | "Same SAE, four different verdicts" | Mixed evidence labels must be shown per cell. Cells without data must say **"not measured"** | G15 |
| F8 | Contrast presets (four) **[VERIFIED numbers; live behaviour]** | RQ3, RQ4 | M5, R4, M4, IMP-L | (a) L8 base → R2 TopK: ΔCE 0.133 → 0.062 test; GoT re-fit 0.061 → 0.056 "no clear change". (b) L11 TopK vs ReLU: EV 0.815 vs 0.757; causal 0.620 vs 0.677. (c) L11 R4 KL: ΔCE 0.096 → 0.081 test; causal 0.694 → 0.671 val. (d) L3 TopK Method A: frozen-MLP gap −0.098 [−0.107, −0.089], re-fitted −0.005 [−0.104, +0.094]; ΔCE unchanged | Live: F1–F3. Static: F7 | "Improving one property did not improve the other" | (b) is not an architecture ranking (C7 caveat). (c) is validation. (d) has a pooled truth probe below 0.70 at L3, so truth there is descriptive | G15, G9 |
| F9 | Gemma cross-model panel, precomputed **[VERIFIED]** | RQ1 generality | M6, R3, A4 | Table m6 (Section 7.5) | Static | "The random-error result is not GPT-2-specific" | Different SAE family, hook, width and context; no ranking of the models | G15 |
| F10 | Recorded fallback outputs **[NEW]** | Reliability | Output of the verified backend on pre-selected validation prompts | none yet | Backend CLI, frozen JSON | "Recorded output of the verified backend at revision X" | Must never be presented as live | G16 |

**Category summary.**

| Category | Features |
|---|---|
| Already verified results | F5 data, F7, F8 numbers, F9 |
| Supported by existing code, not integrated | F1, F3 (single draw), F4, F6 |
| New implementation | F1 endpoint, F2 per-prompt metrics, F5/F7 export, F10 |
| Needs scientific validation | F3 multi-draw averaging; agreement of the backend with Phase 0 (G9) |

---

## 7. The four selected layers

### 7.1 Selection criteria

Which methodologies were actually run at which layer decides the choice. This is the coverage of GPT-2
`hook_resid_pre` layers, from the checkpoint registry and results folders:

| Layer | Base SAEs, 3 architectures × 3 seeds | R2 scaled | R4 KL | IMP-L (Method A / OWT-only / output-KL) | TSP | Causal site (M4) | PCA-CM | Truth probe informative (pooled cities original logistic AUROC) |
|---|---|---|---|---|---|---|---|---|
| 0 | ✓ (JumpReLU s42 unmatched) | | | | | | | — |
| 1 | ✓ | ✓ | | | | ✓ persona slot | | **no** (0.52) |
| 2 | ✓ | | | | | | | no |
| 3 | ✓ | | | ✓ | | | | borderline (0.65 logistic; MLP 0.84) |
| 4–5, 7 | ✓ | | | | | | | yes |
| 6 | ✓ (+ historical "resume" SAEs) | | | pilot fine-tunes only | | | | yes |
| 8 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ final token | ✓ | yes (0.84) |
| 9 | ✓ | | | ✓ | | | | yes |
| 10 | ✓ | | | | | | | yes |
| 11 | ✓ | ✓ | ✓ | | ✓ (L11 TopK) | ✓ final token | ✓ | yes (0.82) |

**Why these layers.**
* **L1, L8 and L11 are forced.** All confirmed-test evidence (M5, H1-TEST) and all causal evidence exist only there.
* **The fourth layer must add something those three lack.** The candidates are L3, L6 and L9.
  * **L3** adds three methodological results not available elsewhere in creditable form:
    1. the depth at which the SAE error stops being reliably worse than random (ρ < 1 for a JumpReLU seed; JumpReLU
       mean 1.12, TopK 1.29);
    2. the cleanest "frozen reader moves, re-fitted reader does not" Method A result, TopK −0.098 against −0.005;
    3. the only layer where output-KL passes every guard for all three architectures, giving a behaviour gain with a
       truth **regression** for ReLU and TopK.
  * L3 also has a pristine fresh-cities test of the public SAE: re-fitted gap +0.045 [+0.022, +0.068], LOSS (XF).
  * **L9** duplicates L8's methodology. Its output-KL ReLU/JumpReLU cells are not creditable at L8 or L9.
  * **L6** carries mostly PILOT fine-tunes, the retired circular "truth-aware" objective and the older "resume"
    checkpoints.
  * **L2** is the alternative if the random-error exception should be emphasised: it has 5 of the 7 runs with ρ < 1.
    It has no fine-tunes, however.

**Limitation stated up front.** The four layers do **not** support a full layer × method grid:
* R2 exists only at L1/8/11, and R4 only at L8/11.
* Method A exists at L3/8 (and L9).
* Causal sites exist at L1/8/11.
* Truth is informative at L8/11, borderline at L3 and uninformative on the pooled task at L1.

The card shows **"not measured"** for blank cells and never interpolates. Gemma layers are not mixed in: they use a
different hook (`resid_post`), SAE family, width and L0. Gemma gets its own panel (7.5).

### 7.2 Per-layer verified numbers (base SAEs; ReLU / TopK / JumpReLU)

**Labels:** EV is TEST, mean ± sd over 3 seeds with sd ≤ 0.002. ΔCE, KL, top-1 and ρ are VALIDATION, mean over 3
seeds. M2 and M4 are VALIDATION.

**Sources:**
* `tables/t_reconstruction.tex`
* `results/openwebtext/spliced_evaluation/per_run.csv`
* `results/shared/m2_four_level_faithfulness/summary_by_layer_arch.csv`
* `tables/t_m4.tex`
* `results/repe/repe_lm_representation_preservation/` (via `tables/t_rlm_layers.tex`)

| Metric | L1 | L3 | L8 | L11 |
|---|---|---|---|---|
| Hook | `blocks.1.hook_resid_pre` | `blocks.3.hook_resid_pre` | `blocks.8.hook_resid_pre` | `blocks.11.hook_resid_pre` |
| OWT test EV ↑ | .937 / .921 / .933 | .905 / .906 / .915 | .805 / .840 / .844 | .757 / .815 / .815 |
| OWT test L0 | 132 / 128 / 129 | 132 / 128 / 129 | 132 / 128 / 130 | 133 / 128 / 132 |
| Spliced ΔCE ↓ (nats) | .019 / .026 / .009 | .078 / .057 / .040 | .223 / .126 / .117 | .358 / .213 / .225 |
| Spliced KL ↓ | .023 / .029 / .015 | .094 / .067 / .054 | .243 / .144 / .136 | .369 / .218 / .232 |
| Top-1 agreement ↑ | .919 / .912 / .930 | .835 / .861 / .865 | .723 / .783 / .778 | .695 / .766 / .757 |
| ρ = ΔCE_SAE / ΔCE_random (mean; min) | 2.10; 1.98; 1.26 (min .87) | 1.87; 1.29; 1.12 (min .94) | 2.06; 1.41; 1.37 | 2.42; 1.87; 2.04 |
| GoT cities original logistic AUROC | 0.52 (uninformative pooled) | 0.65 (borderline) | 0.84 | 0.82 |
| GoT re-fitted logistic gap ↓ | n/a | .075 / .027 / .114 (descriptive) | .034 / .061 / .085 | .105 / .110 / .126 |
| GoT frozen logistic gap vs noise | .022 vs .018 (TopK .012 / .016) | .150 / .137 / .146 vs ≈ .137 | .272 / .287 / .276 vs .25–.27 | .270 / .250 / .249 vs .22–.23 |
| Persona re-fitted gap ↓ | .095 / .083 / .097 | .170 / .156 / .144 | .212 / .156 / .162 | .180 / .149 / .118 |
| Persona per-pair cosine cos(Δ, Δ̂) | .52 / .37 / .38 | .56 / .38 / .43 | .56 / .39 / .44 | .56 / .43 / .48 |
| Causal T_rec/T_full ↑ (site; T_full) | .938 / .931 / .968 (persona slot; .0435) | not measured | .621 / .625 / .665 (final; .0220) | .677 / .620 / .678 (final; .0430) |
| GoT truth-preference pair accuracy, behavioural (original .821) | .818 | .813 | .814 | .739 |

### 7.3 Training-method results at the four layers

| Layer | Method | Result | Evidence | Source |
|---|---|---|---|---|
| L1 | R2 TopK (C1) | NMSE .0787 → .0248; ΔCE .0221 → .0056 | confirmed test | `t_m5.tex` |
| L1 | R2 BatchTopK vs old JumpReLU (C3) | ΔCE .0088 → .0019 | confirmed test, but does not survive S1 | `t_m5.tex`; App. C |
| L1 | R2 TopK pair cosine | .340 → .476 | confirmed test | `t_h1test.tex` |
| L3 | Method A, TopK | frozen-MLP gap −.098 (consistent); frozen logistic +.007; re-fitted −.005; GoT relative error −74 %; OWT ΔCE ±.001 | validation | `t_impl_layer3.tex`, `t_impl_readers.tex` |
| L3 | Method A, ReLU / JumpReLU | frozen-MLP −.018 / −.012, not consistent | validation | same |
| L3 | Output-KL, all 3 architectures | behaviour PRELIMINARY IMPROVEMENT (ΔCE −.003 to −.009); truth REGRESSION for ReLU and TopK; L0 +3.5 % / 0 / +4.6 % (within the ±5 % guard) | validation | `t_impl_summary.tex`, `t_impl_layer3.tex` |
| L8 | R2 TopK | NMSE .160 → .094; ΔCE .133 → .062; GoT re-fit .0607 → .0558, no clear change | confirmed test | `t_m5.tex` |
| L8 | R2 TopK, causal | .602 → .729 (Holm p .021) | test, fragile (S1 p .156) | `t_h1test.tex` |
| L8 | R4 KL vs MSE control | ΔCE .0623 → .0514; NMSE −2.1 % (regression); no change in causal or information measures | test (ΔCE) / validation | `t_m5.tex`, `t_r4.tex` |
| L8 | Method A (E3), causal | unchanged: .615–.668 across architectures | validation | `t_e3.tex` |
| L8 | Output-KL, ReLU / JumpReLU | NOT CREDITABLE: L0 guard failed | validation | `t_impl_summary.tex` |
| L8 | TSP | −.021 AUROC in distribution; 0/4 on fresh cities | validation / pristine test | §5.4; XF README |
| L8 | PCA at k = 128 | R2 ReLU .012 vs PCA .058 (better); res-jb .025 vs .058 | validation | `t_pcacm.tex` |
| L11 | R2 TopK | NMSE .185 → .111; ΔCE .204 → .096; GoT re-fit .101 → .078, no clear change | confirmed test | `t_m5.tex` |
| L11 | R4 KL | ΔCE .0964 → .0807 (test); causal .694 → .671, regression on every seed (validation) | mixed | `t_m5.tex`, `t_r4.tex` |
| L11 | PCA at k = 128 | R2 ReLU advantage −.056 confirmed (Holm) | test (rows exposed before) | §5.2 |
| L11 | TSP (TI-1) | −.042 in distribution | validation | §5.4 |

### 7.4 Statistical uncertainty to display per layer

**Minimum detectable effects** (App. B):

| Quantity | MDE |
|---|---|
| Causal share of one SAE, L1 | 0.013–0.017 |
| Causal share of one SAE, L8 | 0.054–0.107 |
| Causal share of one SAE, L11 | 0.036–0.069 |
| Truth re-fit gap, one SAE, on test | 0.030–0.048 |
| Truth difference between SAE families | 0.05–0.09 |

* **Seed sd** is reported as is. For EV it is ≤ 0.002; for causal shares it is 0.004–0.039.
* **Representativeness band per layer:** the A4 per-document p10–p90 for KL and top-1 (Section 3).
* **Live inference:** all four layers use in-house GPT-2 SAEs that are present locally (registry: 780/780 files
  present). R2 is available at L1/8/11, R4 at L8/11 and IMP-L at L3/8.

### 7.5 Gemma panel (separate; not one of the four layers)

**Table m6** (validation; 512 Pile documents; one SAE per layer; layers not ranked):

| Gemma layer | L0 (release / measured) | EV | ΔCE, SAE | ΔCE, random | KL | Top-1 agreement | d [95 % CI] |
|---|---|---|---|---|---|---|---|
| 5 | 68 / 69.5 | .813 | .071 | .029 | .082 | .887 | .041 [.036, .046] |
| 12 | 82 / 84.8 | .770 | .115 | .039 | .120 | .857 | .077 [.073, .082] |
| 19 | 73 / 75.1 | .789 | .177 | .080 | .179 | .838 | .099 [.094, .105] |

* **Width and sparsity:** 36/36 SAEs have SAE damage > random, with ratio 1.4–6.2 (R3).
* **At 128-token context:** ratio 0.7–3.0. H-G1 is supported in 49/52 cells (uncorrected, descriptive).

---

## 8. Proposed backend architecture

### 8.1 Reuse versus new

| Need | Reuse | New |
|---|---|---|
| GPT-2 model and splice hook | `src/models/backends.py:GPT2Backend` (TransformerLens `gpt2-small`, default processing, `run(ids, splices, capture)`) | — |
| SAE loading (base, IMP-L, R2 `modern_v1`, R4) | `src/evaluation/faithfulness_metrics.load_sae`; `src/sae/modern_sae.py` | — |
| Checkpoint lookup and provenance | `docs/checkpoint_registry.csv`; `src/sae/checkpoint_registry.py` | Whitelist of served checkpoints (`demo_catalog.json`) |
| Metric formulas | `owt_eval`, `noise_like_error` in `scripts/shared/spliced_reconstruction_evaluation.py` | Single-document wrapper (importing the script's functions, not copying them) |
| Gemma, optional | `GemmaBackend`; `pile_splicing.JumpReLUSAE` | Only if decision D2 = live |
| Precomputed data | `website/scripts/export_data.py` (asserts documented values) | Add A4 per-document percentiles, IMP-L L3, R4, M4, XF, ctx128 and E1 exports |
| HTTP | none in the venv: no FastAPI or Flask installed | Python stdlib `http.server.ThreadingHTTPServer` (no new dependencies), **or** FastAPI + uvicorn (decision D4) |

**Proposed new files (minimal).** Everything lives under a new top-level `demo_backend/`. Research files are not
touched.

```
demo_backend/
  server.py            # HTTP layer: /v1/health, /v1/catalog, /v1/next-token; input validation; CORS for localhost
  splice_service.py    # loads GPT2Backend once; LRU cache of SAEs; implements the computation in 8.3
  catalog.py           # builds demo_catalog.json from docs/checkpoint_registry.csv (whitelist + SHA-256 + labels)
  verify_backend.py    # Section 9 gate; writes verification_report.json (hash-stamped)
  record_fallback.py   # writes fallback/*.json from the verified backend for pre-selected prompts
  tests/test_demo_backend.py
```

### 8.2 Architecture diagram

```
 Browser (website/, React+Vite, dark)                      Precomputed, VERIFIED (static JSON, built offline)
 ┌───────────────────────────────────┐                     ┌────────────────────────────────────────────────┐
 │ §2 Splice Lab ── POST /v1/next-token ──────┐            │ export_data.py → research.json                  │
 │ §3 Four-property card  ◄───────────────────┼────────────│  ← results/*/ CSVs + manuscript tables (git rev, │
 │ §4 Contrast presets    ◄───────────────────┤            │    SHA-256 per source; asserts documented values)│
 │ status chip: LIVE / RECORDED / OFFLINE     │            └────────────────────────────────────────────────┘
 └───────────────────────────────────┘        │
                                              ▼
 demo_backend/server.py (localhost:8000; SSH-tunnelled to presenter laptop)
   └─ splice_service.py
        ├─ GPT2Backend (src/models/backends.py) ── TransformerLens gpt2-small, fp32, cuda (A10G)
        ├─ load_sae (src/evaluation/faithfulness_metrics.py) ◄─ checkpoints in results/** (whitelisted, SHA-256 checked)
        ├─ controls: identity, norm-matched random error (noise_like_error)
        └─ metrics: KL(p‖p̂) full vocab, ΔCE, top-1 (owt_eval formulas)
   └─ refuses /v1/next-token unless verification_report.json matches current code + catalog hashes
```

### 8.3 Exact computation for one request

**Inputs.** `text`, `layer ∈ {1, 3, 8, 11}`, `sae_id` (catalog key: family / architecture / seed), `positions ∈
{all_non_bos (default), final}`, `n_random` (default 8), `top_k` (default 10).

1. **Tokenisation.** `ids = [50256] + GPT2TokenizerFast('gpt2').encode(text)`, which equals `model.to_tokens(text,
   prepend_bos=True)`. Reject when the non-BOS length is under 2. Reject when T > 128, the SAE training context:
   N7 shows SAEs fail beyond it. Tensor `[1, T]`.
2. **Original pass.**
   * `logits_o = model.run_with_hooks(ids)` gives `[1, T, 50257]`.
   * `lp_o = logits_o.float().log_softmax(-1)`.
   * At the same time, `capture={L}` returns `x = resid_pre_L`, shape `[1, T, 768]` in fp32.
3. **SAE encode and decode** on the mask `M`:
   * all_non_bos: positions 1..T−1;
   * final: position T−1 only.
   * Compute `x̂, z, _ = sae(x[M])`. Base SAEs give z `[m, 3072]`; R2 and R4 give `[m, 12288]`.
   * Site metrics: EV, cosine, mean L0 = mean #(z > 0) on these positions.
4. **Replacement.** A second pass with `splices={L: [(0, sae_fn, M)]}`. Positions outside M, including BOS, are left
   untouched. This gives `lp_s`.
5. **Controls.**
   * Identity pass: `fn = x.clone()`.
   * `n_random` passes with `x + ‖x − x̂‖·u/‖u‖`, where u is Gaussian, per token.
   * The random passes are batched as `[n_random, T]`.
   * Generator seed: `20261107 + 1000·L + seed + arch_index + hash(prompt) mod 1e6`, logged in the response.
6. **Final-position next-token output.**
   * `p_o = exp(lp_o[0, T−1])`, `p_s = exp(lp_s[0, T−1])`.
   * Return the union of the top-k tokens of p_o and p_s, each with p_o, p_s and the mean p over random draws.
   * `kl_final = Σ_v p_o(v)·(lp_o(v) − lp_s(v))` over all 50,257 v. This is KL(original ‖ spliced), the code's
     direction: `(lo.exp()*(lo-ls)).sum(-1)`.
   * `top1_same = argmax p_o == argmax p_s`.
7. **Whole-prompt metrics.** These are `owt_eval` with n = 1, using prediction mask `1 ≤ t ≤ T−2`:
   * `kl_mean` = mean over t of KL_t;
   * `delta_ce` = mean over t of [−lp_s(t, ids[t+1]) + lp_o(t, ids[t+1])];
   * `top1_rate`.
   * The same three for the identity and random controls.
   * `ratio = delta_ce_sae / mean(delta_ce_random)`, reported only if the denominator > 1e-4. Otherwise "undefined".
8. **Provenance.** Model revision, checkpoint path, SHA-256, OWT L0 and matched flag, evidence label of the SAE family,
   backend git revision, and the verification report hash.

**Comparison of the two paths.** Both paths use identical token ids, the same hooked model and the same fp32
log-softmax. Every difference is attributable to the replaced positions, and the identity control proves this per
request.

**GPT-2 alone or with Gemma?**
* GPT-2 alone is sufficient for the live demo: every selected layer, architecture and training method is GPT-2.
* Gemma adds one scientific point, that the random-error result generalises across models (C1). The precomputed panel
  makes that point without the risks of a live Gemma model:
  * bf16 numerical floor, KL ≈ 0.0008;
  * a different hook, so no layer correspondence;
  * 9.8 GB of weights under Gemma terms;
  * longer cold start.
* Recommendation: GPT-2 live; Gemma precomputed. Live Gemma is an optional stretch (decision D2).

### 8.4 API schemas (compatible with the existing `website/src/lib/inference.ts`, extended)

**Endpoints.**
* `GET /v1/health` returns `{model, model_revision, backend_rev, torch, transformer_lens, verified: bool,
  verification_report_sha256}`.
* `GET /v1/catalog` returns `[{sae_id, layer, family, architecture, seed, d_sae, owt_l0, matched, evidence_label,
  checkpoint_sha256}]`.
* `POST /v1/next-token`:
  * **Request:** `{text, layer, sae_id, positions, n_random, top_k}`.
  * **Response:** `{tokens: [str], n_tokens, final: {top: [{token, p_original, p_sae, p_random_mean}], kl, top1_same},
    prompt: {sae: {kl_mean, delta_ce, top1_rate}, identity: {...}, random: {mean, min, max per metric}, ratio},
    site: {ev, cosine, l0_mean}, provenance: {...}, warnings: [...]}`.

**Errors.**

| Status | Cause |
|---|---|
| 400 | Empty text, T > 128, unknown `sae_id`, or layer not served |
| 503 | Model not loaded, or verification not passed |
| 500 | Exception; the message is returned and no partial numbers are sent |

**Warnings.**
* "fewer than 8 predictions: metrics very noisy".
* "SAE L0 on this prompt deviates > 25 % from OWT L0".

### 8.5 Resources and latency (estimates; measured in G14)

| Resource | Estimate |
|---|---|
| GPU | NVIDIA A10G, 23 GB, currently idle |
| Model memory | GPT-2 Small fp32 about 0.5 GB |
| Base SAE checkpoints | 19 MB each |
| R2 / R4 checkpoints | about 63–76 MB each |
| Whole served catalogue | about 110 checkpoints, ≤ 4 GB, which fits on the GPU. An LRU cache of about 24 with preset prewarming is safer |
| RAM | 15 GB (13 GB free) |
| Disk | 123 GB free |
| Latency, unmeasured | Per request: 1 original + 1 SAE + 1 identity + 1 batched random pass at T ≤ 128. Expected < 150 ms warm on the A10G. Cold SAE load about 0.2–0.5 s. Server start, including TransformerLens load, about 10–20 s |
| AWS | No new infrastructure. This EC2 instance already hosts the GPU, models and checkpoints. Access is by SSH tunnel |
| Licensing | In-house checkpoints are covered by the repository's MIT licence, but they are not public (registry, Zenodo packaging in progress elsewhere). Gemma weights fall under the Gemma Terms of Use. The live backend therefore stays private and local. A public static site may contain only exported numbers, as the current website README already states |

---

## 9. Mandatory backend verification gate

Frontend work starts only after every **critical (C)** test passes. All tests use validation rows only. OWT test,
RepE-LM test (spent) and fresh-city test rows are never read.

**Tolerance basis.**
* The reference Phase-0 run used the same GPU type and the same torch 2.14.1+cu130.
* Its own pipeline thresholds were:
  * determinism max |Δ log p| < 1e-5;
  * GoT/RepE cache vs fresh < 1e-3 absolute;
  * OWT fp16 cache < 1e-2 relative.
* Manuscript values are reported to 3 decimals.

| ID | Test | Purpose | Reference implementation | Expected result | Tolerance | Pass/fail | Crit. |
|---|---|---|---|---|---|---|---|
| G1 | Environment pin | Same stack as the research | `run_info.json` | torch 2.14.1+cu130; TransformerLens 3.9.0; gpt2 snapshot 607a30d | exact | Mismatch → stop | C |
| G2 | Tokenisation | Correct BOS and ids | `model.to_tokens(prepend_bos=True)`; cached OWT validation `tokens` in `data/activations/gpt2_small/validation/chunk_*.pt` | Identical id sequences for all 100 validation sequences | exact | Any mismatch → fail | C |
| G3 | Checkpoint identity | Right file served | `docs/checkpoint_registry.csv` | SHA-256 equal for every catalog entry; architecture, d_sae and k match the config | exact | Any mismatch → fail | C |
| G4 | Catalog validity | Only matched, creditable SAEs served | `matched_10pct`; IMP-L `criteria.json` | Unmatched runs and not-creditable output-KL ReLU/JumpReLU at L8 are excluded or flagged | exact | — | C |
| G5 | Activation site and shape | Exact intervention location | `pipeline_checks.csv` logic | Captured `resid_pre_L` is `[1, T, 768]`; equals the fp16 OWT cache | ≤ 1e-2 relative max abs (same rule as Phase 0) | — | C |
| G6 | Identity intervention | Hook changes nothing by itself | Phase-0 identity rows; M6 gate G3 | max \|lp_identity − lp_o\| and KL | ≤ 1e-5 and KL ≤ 1e-7 | — | C |
| G7 | Determinism | Repeatable output | Phase-0 determinism check | Two unmodified passes and two SAE passes are identical | ≤ 1e-5 | — | C |
| G8 | Metric unit tests | Formulas and KL direction | Independent NumPy implementation; hand-built asymmetric distributions | Σp = 1 ± 1e-5 over 50,257; KL ≥ 0; KL(p‖q) ≠ KL(q‖p), checked by an asymmetric example; ΔCE sign; masks equal `owt_eval` | 1e-6 | — | C |
| G9 | **Reproduce Phase 0** | Agreement with the research | `results/openwebtext/spliced_evaluation/per_run.csv` | For every served base SAE at L1/3/8/11 (36 runs), the backend's own functions over the 100 OWT validation sequences reproduce `owt__delta_ce`, `owt__kl_mean` and `owt__top1_agreement` | \|Δ\| ≤ 5e-4 nats for KL/ΔCE; ≤ 0.002 for top-1 (below the 3-decimal reporting precision) | Any run outside → fail | C |
| G10 | Reproduce the random control | Control correctness | `per_run.csv` `norm_matched_random_error` rows | Same seeding → same values within G9 tolerance. If the generator order differs: the mean over 10 draws is within the 95 % range of the draw distribution, and ρ is within ±5 % | as stated | — | C |
| G11 | Multi-draw averaging [NEEDS VALIDATION] | The new n-draw display is unbiased | G10 data | The mean over n = 8 draws per prompt, averaged over the 100 documents, equals the single-draw aggregate within its seed spread | ±5 % | — | C |
| G12 | Reproduce R2 / R4 / IMP-L | Training-method selectors are correct | R2 validation tables; `t_r4.tex`; `multilayer_finetune/summary.csv` | OWT ΔCE and KL for served R2 (L1/8/11), R4 (L8/11) and IMP-L (L3/8) | same as G9 | — | C |
| G13 | L0 display | Sparsity honesty | `all_layers_per_run.csv` | Backend OWT-validation L0 equals the recorded L0. The per-prompt L0 is shown with a warning when it deviates by more than 25 % | ±1 % | — | C |
| G14 | Latency and robustness | Live reliability | — | Warm p95 < 500 ms; 200 sequential requests without memory growth (< 50 MB); cold start < 60 s; malformed inputs → 400 | — | — | C |
| G15 | Precomputed-number integrity | No fabricated values | Extended `website/scripts/export_data.py` + `src/test/data.test.ts` | Every displayed number traced to path + git rev + SHA-256. Asserts against manuscript tables (e.g. `t_m5`, `t_m4`, `t_m6`) | exact to the printed decimals | — | C |
| G16 | Fallback recording | Recorded equals live | `record_fallback.py` | Re-running live reproduces the recorded JSON | G9 tolerance | — | Non-crit. |
| G17 | Context guard | No out-of-distribution claims | N7 | T > 128 → 400; no truncation done silently | exact | — | C |

**Outcome.** `verify_backend.py` writes `verification_report.json`, containing per-test results, code and catalog
hashes, and a timestamp. The server refuses `/v1/next-token` unless the report hashes match the running code, so a
code change re-locks the demo. Estimated GPU time is about 10–20 minutes: Phase 0 took 510 s for 108 SAEs on three
datasets, and G9–G12 need about 90 SAEs on OWT only.

---

## 10. Frontend plan

### 10.1 Single page or multi-page?

**Recommendation: one page, four sections, in presentation order.**
* The existing website has 7 routes, a toy-model playground and three dashboards. That is too much navigation for a
  talk.
* Its numbers were exported on 2026-11-17 from revision 20b7c98. They predate:
  * the A4 ctx-128 result;
  * the PCA-CM held-out test;
  * the cross-model XT-G/DX analysis;
  * SIL;
  * E1;
  * the XF fresh-city failure.
* Specifically, `Conclusions.tsx` still says "no mediation test" and lists TSP as supported, without the
  non-replication.

**Plan.**
* Reuse the codebase: React 18, Vite, Tailwind dark palette, Recharts, the evidence-label components, and the 41
  existing tests.
* Add one route, `#/demo`, as the presentation page.
* Refresh the export.
* Leave the old routes unlinked from the demo, or delete them later with approval.
* No new npm dependencies: Node 22.12 and `node_modules` are present.

### 10.2 Sections

**Visual rules.** Dark theme. A source footnote and evidence chip on every number. Live numbers in one accent colour;
VERIFIED numbers in neutral.

**§1 "What does faithful mean?"** (static, about 30 s of talk)

| Aspect | Content |
|---|---|
| Purpose | Frame the four properties |
| RQ | All |
| Display | `fig_framework` (SVG) and four property chips with a one-line definition each |
| Interaction | None |
| Backend | None |
| Takeaway | "Faithfulness is four questions, not one" |

**§2 Splice Lab** (live)

| Aspect | Content |
|---|---|
| Purpose | Show behavioural faithfulness and the random-error control on real GPT-2 |
| RQ | RQ1 |
| Display | Prompt box; layer tabs L1 / L3 / L8 / L11; architecture and training-method dropdowns (only creditable checkpoints); top-k bar chart; whole-prompt KL / ΔCE / top-1 for SAE, random (range) and identity; position on the A4 reference band |
| Interaction | Edit the prompt, switch layer or SAE, toggle "final position only" |
| Backend | `/v1/next-token` |
| Visualisation | Paired horizontal bars. A strip plot of the reference distribution with the prompt marked |
| Evidence | C1, C3, C8 |
| Takeaway | "Deeper layers: the reconstruction changes predictions more, and the SAE's error is usually worse than random noise of the same size" |

**§3 "Same SAE, four verdicts"** (static, VERIFIED)

| Aspect | Content |
|---|---|
| Purpose | The thesis |
| RQ | RQ1–RQ3 |
| Display | A 4 × 4 matrix: layer × property, for the SAE selected in §2 (follows the selection). Each cell shows value, evidence chip and MDE. Blank cells say "not measured" |
| Visualisation | The matrix plus one small-multiple line chart of EV, ΔCE and causal share across the four layers |
| Evidence | Section 7.2 |
| Takeaway | "Reconstruction tracks behaviour, but not truth information or causal preservation" |

**§4 "Training better SAEs"** (live + VERIFIED)

| Aspect | Content |
|---|---|
| Purpose | RQ4 trade-offs |
| Display | Four preset buttons (F8 a–d). Each runs the live splice for both SAEs on the current prompt, and shows the VERIFIED before → after table for the other properties with labels, including NO CLEAR CHANGE and REGRESSION |
| Evidence | C8, C9, C11, N1 |
| Takeaway | "Each method improved what it optimised and little else" |

**§5 Cross-model note** (static, optional)
* The M6 table and the "36/36 Gemma Scope SAEs" statement, with the caveat "different SAE family; not ranked".

**Status chip** (always visible): `LIVE (verified <hash>)`, `RECORDED`, or `OFFLINE: verified results only`.

### 10.3 Wireframe

```
┌──────────────────────────────────────────────────────────────────────── [LIVE · verified a1b2c3] ┐
│ §1  Is an SAE reconstruction a faithful stand-in?  [Reconstruction][Information][Behaviour][Causal]│
│     (framework figure)                                                                            │
├───────────────────────────────────────────────────────────────────────────────────────────────────┤
│ §2  SPLICE LAB                     Layer: (L1)(L3)[L8](L11)   SAE: [TopK · base · seed 42 ▾]      │
│ Prompt: [ The capital of the United States is ____________________________ ] (23 tokens, ≤128)    │
│ Next token after "...is"           original ███████ 0.41 " Washington"                            │
│                                    SAE      █████   0.29                                           │
│                                    random   ██████  0.37 (range .33–.40)                           │
│  ... top-10 union ...                                                                             │
│ Whole prompt   KL(p‖p̂)  ΔCE    top-1   │ Reference (512 OWT docs, VERIFIED A4):                  │
│   SAE          0.15     0.12   0.78    │ KL  |----[p10 .10]---●--[p90 .19]----|  this prompt: ●  │
│   random (n=8) 0.09     0.07   0.86    │                                                          │
│   identity     0.000    0.000  1.00    │ ratio SAE/random = 1.7  (research L8 TopK mean 1.41)     │
├───────────────────────────────────────────────────────────────────────────────────────────────────┤
│ §3  SAME SAE, FOUR VERDICTS (VERIFIED)          TopK, 3 seeds                                      │
│          Recon EV[test]  Behaviour ΔCE[val]  Truth re-fit gap[val]  Causal share[val]               │
│   L1     .921            .026                not informative        .931                            │
│   L3     .906            .057                .027 (descriptive)     not measured                    │
│   L8     .840            .126                .061                   .625 ± .039                     │
│   L11    .815            .213                .110                   .620 ± .004                     │
├───────────────────────────────────────────────────────────────────────────────────────────────────┤
│ §4  TRAINING BETTER SAEs   [a L8 scale data] [b L11 EV≠causal] [c L11 KL fine-tune] [d L3 Method A]│
│   live: KL 0.15 → 0.07 on this prompt     VERIFIED: ΔCE .133→.062 (TEST)  truth gap .061→.056     │
│                                            NO CLEAR CHANGE (TEST)  causal .602→.729 (TEST, fragile)│
└───────────────────────────────────────────────────────────────────────────────────────────────────┘
```

The numbers in the §2 wireframe are illustrative layout only. They will be replaced by backend output, and are never
shown as results.

### 10.4 Presentation flow (about 6–8 minutes)

1. **§1, 30 s:** the four properties.
2. **§2, 2 min:**
   * Type a prompt and show L1: almost nothing changes.
   * Switch to L8 and L11: predictions shift.
   * Point at the random-error bar: the SAE error is worse than noise.
   * Point at the reference band: this prompt is typical or not.
3. **§3, 1.5 min:** "But does this mean truth is preserved?" Read across one row of the matrix.
4. **§4, 2 min:**
   * Preset (a): behaviour halves, truth unchanged.
   * Preset (b): higher EV, less causal.
   * Optionally (d): the frozen reader is fooled.
5. **Close, 30 s:** "Necessary but not sufficient."
6. **Fallback:** if the chip is not LIVE, the same flow runs on RECORDED outputs for three pre-selected validation
   prompts. The prompts are chosen by rule, as the p10 / p50 / p90 documents of per-document KL at L8 TopK, never
   hand-picked.

---

## 11. Research PDF content plan (about 12 pages, A4)

**Build.** Reuse the `submission_prep/build_second_audit_pdf.py` approach (matplotlib + reportlab), or TinyTeX, which
is installed. Every table is generated from CSVs by script, never typed by hand.

| Page | Section | Content | Tables / figures | Authoritative sources |
|---|---|---|---|---|
| 1 | A. Overview | Problem, why faithfulness matters, the one-sentence answer, 4 key numbers | Key-results box | Abstract; §1; §8 |
| 2 | B. Scope | Models, hooks, SAEs (base, R2, public, fine-tunes), datasets and splits, RQ1–4, the four properties, evidence labels | Scope table | §4.1–4.3; `tables/t_overview.tex`; §4.6 |
| 3 | C. Architecture | Original path vs spliced path; encode/decode equations; BOS rule; where controls enter | `fig_framework.pdf` (from `architecture/diagrams/build_sae_architecture.py`); `fig_methods.pdf` | §1 Fig. 1; §4 Fig. 2 |
| 4 | D1. Reconstruction and behaviour | For each: problem → why → how → baseline (identity, random error, mean ablation) → metrics (EV, NMSE, L0, ΔCE, KL, top-1, loss recovered, ρ) → what it establishes | Small equations box | §3 (background eqs.); §4.4; §5.1 |
| 5 | D2. Information | Frozen vs re-fitted readers; noise reference; PCA under 3 constraints; A/B city groups; AUROC gap | `fig_methods` (a, b) | §5.2; App. A–B |
| 6 | D3. Causal and improvement methods | Site sweep, decomposition T_rec/T_err/I, SIL; R2, R4, Method A, TSP; statistics (paired seeds, Welch, Holm, BH, MDE) | Methods summary table | §4.5–4.6; §5.3–5.4; App. B |
| 7 | E1. Why these four layers | Coverage matrix and selection argument | Table 7.1 | This plan, 7.1; checkpoint registry |
| 8 | E2. Four layers × four properties, base SAEs | Table 7.2 (trimmed); chart of EV, ΔCE, causal share by layer, with seed sd and MDE | Table + 1 chart | Section 7.2 sources |
| 9 | E3. Training methods at the four layers | Table 7.3 with evidence labels; chart of before/after for behaviour vs truth (M5) | Table + 1 chart (`fig_scaling` subset) | `t_m5`, `t_r4`, `t_impl_layer3`, `t_e3`, `t_h1test` |
| 10 | F. Methodological conclusions | Per methodology, what we learned; negative and inconclusive results N1–N8; Gemma box (M6, 36 SAEs) | Gemma table m6 | §5; §6; `t_m6`, `t_finalphase` |
| 11 | G. Interactive demonstration | What the live demo computes (8.3), how to read KL, ΔCE and ρ, what it cannot show, live vs recorded vs verified | Diagram 8.2 (simplified) | This plan; `verification_report.json` |
| 12 | H. Limitations and conclusion | Coverage, readers, confounds, power, context length, previously exposed test rows, no mediation shown; final conclusion; source index | Source index table | §7; §8; App. I–J |

**Rules.**
* Every number carries its evidence label.
* Every table caption names its source file.
* A verification script asserts each PDF number against its source CSV or manuscript table, in the same way as G15.

---

## 12. Implementation roadmap

| Phase | Tasks | Reuse | New files | Depends on | Time | Compute | Acceptance | Risks | Fallback |
|---|---|---|---|---|---|---|---|---|---|
| 1 Backend | Catalog whitelist; splice service; HTTP server; unit tests | `backends.py`, `load_sae`, `owt_eval` / `noise_like_error`, registry | `demo_backend/*` (6 files) | D1, D4 decided | 6–8 h | A10G, minutes | Unit tests pass; endpoints return the schema | Importing script functions without side effects (the script runs `main` under `__main__` only) | Copy formulas with an equivalence test |
| 2 Verification | G1–G17; write the report; record the fallback | Phase-0 outputs, registry, IMP-L / R2 / R4 tables | `verification_report.json`, `fallback/*.json` | Phase 1 | 3–5 h | about 10–20 GPU-min | All critical tests pass | G9 mismatch from TF32 or kernel nondeterminism | Disable TF32; investigate; frontend stays blocked |
| 3 Frontend | Refresh export (A4 percentiles, IMP-L, R4, M4, XF, SIL, E1, ctx128); `#/demo` page; components; tests | Website stack, evidence components, `export_data.py`, `data.test.ts` | `website/src/pages/Demo.tsx`, small component additions, export extensions | Gate passed | 10–14 h | CPU | `npm test` green; every number traced (G15) | Scope creep | Ship §1–§3 first; §4 presets next |
| 4 Integration | SSH tunnel; CORS; browser tests (Chrome/Firefox); dress rehearsal; offline mode | `vite preview` | none | Phase 3 | 3–4 h | — | Full flow 3× without error; offline mode identical except for the chip | Network at the venue | RECORDED mode; static build on a laptop |
| 5 PDF | Generate tables and figures from CSVs; write text; number-assertion script; proofread | Manuscript figures; `build_second_audit_pdf.py` pattern | `pdf/build_project_pdf.py`, output PDF | Section 7 frozen (Phase 3 for page 11) | 8–10 h | CPU | All numbers assert-checked; 12 pages | Over-length | Move detail to the source index |

**Total.** About 30–41 working hours, or 4–5 days. GPU use is under 1 hour.

**Repository hygiene, to be decided before Phase 1:**
* branch;
* whether `website/` (currently untracked on `sae-research`) gets committed;
* CLAUDE.md documentation duties: roadmap and progress entries for the demo work.

---

## 13. Estimated time and resource requirements

* **Hardware.**
  * Everything runs on this instance: A10G 23 GB (idle), 15 GB RAM, 4 vCPUs, 123 GB free disk.
  * No new AWS resources are needed.
* **Data and models.**
  * GPT-2, Gemma-2-2B (9.8 GB), Gemma Scope (11 GB) and res-jb (1.7 GB) are all in `~/.cache/huggingface`.
  * All 780 registered SAE checkpoints are present.
* **Software.**
  * venv: Python 3.14.4, torch 2.14.1+cu130, TransformerLens 3.9.0, transformers 5.21.0, sae-lens 6.54.12.
  * No web framework is installed. The stdlib server needs nothing; FastAPI needs 2 packages (decision D4).
  * Node 22.12.0 with existing `node_modules`.
* **Time.** 4–5 working days (Section 12). GPU time under 1 hour.
* **Live reliability.**
  * High for GPT-2 on localhost through an SSH tunnel.
  * The recorded fallback is **necessary**: venue network and SSH are single points of failure.
  * The static VERIFIED sections need no backend.

---

## 14. Risks, limitations and unresolved decisions

### Risks

| Risk | Mitigation |
|---|---|
| Audience reads next-token agreement as faithfulness | §3 and §4 always visible; explicit "behaviour only" label on §2 |
| Cherry-picked prompts | Fallback prompts chosen by percentile rule; reference band displayed |
| Off-distribution prompts (non-OWT style, short, over 128 tokens) | Length guard; per-prompt L0 warning; short-prompt warning |
| Stale numbers in the existing website | Full re-export with G15 assertions before any display |
| Confusing evidence levels | A chip on every number; "not measured" cells |
| Interference with other work (Zenodo packaging, other sessions) | Read-only use of checkpoints; no writes outside `demo_backend/` and `website/`; no git operations without approval |

### Limitations

* Live inference covers behaviour only.
* Truth and causal numbers are precomputed and mostly validation-level.
* The four layers have incomplete method coverage.
* Gemma is shown only through precomputed numbers.

### Decisions needed from you

| ID | Decision | Recommendation |
|---|---|---|
| D1 | Confirm layers L1 / L3 / L8 / L11 | Confirm. Substitute L2 for L3 only if the random-error exception matters more than the fine-tuning trade-offs |
| D2 | Gemma: precomputed only, or live optional | Precomputed only |
| D3 | Reuse the existing website with a new `#/demo` page, or start a minimal new app | Reuse |
| D4 | HTTP layer: stdlib (no install) or FastAPI + uvicorn (installed into the research venv) | stdlib |
| D5 | Include post-manuscript results (XC-2 Gemma causal, XC-3, M4-G) in the PDF and frontend | Mention only in the PDF's Gemma box, labelled "post-manuscript", or omit for consistency with the manuscript |
| D6 | Deployment: local only, or also a public static build (Vercel config exists) of the VERIFIED sections | Local only for the presentation. Public deployment only after your explicit approval |
| D7 | Branch and commit policy for `demo_backend/`, `website/` and the PDF script; whether to add CLAUDE.md-mandated roadmap and progress entries | Roadmap and progress entries were **not** written by this planning task, at your instruction |

### Terminology note

Your brief's terms map onto the repository as follows:

| Your term | Repository meaning |
|---|---|
| "Pretrained" | The in-house base SAEs (per `docs/results_registry.md`, "pretrained" means *trained by us on OWT*), or the public res-jb / Gemma Scope SAEs |
| "Reconstruction-only" | The OWT-only control and the R2 scaling |
| "Truth-aware" | Method A and TSP |

The original probe-distilled "truth-aware" objective was found circular and is INVALID. It must never be shown.
