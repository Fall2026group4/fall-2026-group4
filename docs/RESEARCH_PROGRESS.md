# Research progress journal: SAE Faithfulness (GPT-2 Small, Gemma-2-2B)

The full chronological history of the project, reconstructed on 2026-11-07 from the evidence listed in §0. Update it after every experiment (see `CLAUDE.md` §1).

**Main research question.** Can we improve SAE reconstruction of frozen LLM activations while preserving truth-related information and causal behaviour across transformer layers?

**Evidence labels:**
* **[VERIFIED]**: artifacts are present on branch `sae-research`, and the numbers were read from files in this working tree.
* **[BRANCH-ONLY]**: the work exists only on an unmerged team branch. Numbers come from that branch's own committed files (read with `git show`), not re-run.
* **[UNVERIFIED]**: claimed in a report, but no artifact was found.

**Evidential status of each result:** EXPLORATORY, VALIDATION, TEST (confirmed on a held-out test split), or INCONCLUSIVE.

**Metric categories, which this journal keeps separate:**
* **reconstruction** (MSE, NMSE = 1 − EV, cosine, L0);
* **representation preservation** (frozen-probe AUROC gaps, direction fidelity);
* **behavioural faithfulness** (activation splicing);
* **causal interventions** (pre-registered, with controls);
* **steering**.

---

## 0. How this history was reconstructed

**Sources:**
* the Git history of all branches (159 commits; `sae-research` = 102);
* `docs/2026-11-04_*` (professor-review report, code audit, methodology changes);
* `docs/migration_manifest.csv`, `docs/experiment_manifest*.csv`, `docs/checkpoint_registry.csv`, `docs/results_registry.md`;
* the results folders and their READMEs;
* team progress reports (`reports/Progress_Report/2026-09-29.md`, and `2026-10-25.md` on `origin/dhruv`).

**Branch structure:**
* `sae-research` was created from `main` at `be138e8` (2026-10-12). Its own work starts with `55ca6e2` (2026-10-30).
* Work on `origin/dhruv`, `origin/simba-got`, `origin/aditi`, `origin/simba-geometry-truth-eda` and `origin/simba-got-stages-gemma-eda` was **never merged** into `sae-research` or `main`. It is documented here as [BRANCH-ONLY].

---

## 1. Project set-up and EDA (2026-09-11 to 2026-09-29). Status: COMPLETED, EXPLORATORY

* **Problem:** establish models, datasets and the research framing.
* **Done:**
  * repository structure, MIT licence, README and `proposal.md`. The original framing was "Are SAE features causally faithful to their auto-generated labels?", with GPT-2 Small and Gemma-2-2B × ReLU/TopK/JumpReLU × OWT/Pile/GoT/RepE.
  * OWT EDA: `results/tables/eda_*.csv`.
  * GoT cities EDA: `results/geometry_of_truth_observations.md`.
* **Key facts:**
  * GoT cities has 1,496 statements, 748 true / 748 false, 748 cities, each appearing once true and once false.
  * It is geographically concentrated: China 384 and India 170 of the cities.
* **Commits:** `d516f43` … `526b3d0`, `8f3814b` (GoT EDA), `354b7ac` (EDA notebook).
* **Process:** progress report 2026-09-29, responding to Instructor Review #2.
  * Steering and detection code moved to `src/`.
  * First tests and fixed seeds added.
  * The `mentions_paris` KeyError fixed.

## 2. Phase 1: pretrained SAE baseline, Feature 974 (2026-09-15). Status: COMPLETED, EXPLORATORY [VERIFIED]

* **Question:** does a public SAE give an interpretable feature for a concept?
* **Setup:**
  * GPT-2 Small at `blocks.8.hook_resid_pre`;
  * SAELens `gpt2-small-res-jb`, d_sae 24,576.
* **Result:** Feature 974 is the top feature at "Paris" (57.5 vs 20.1 for the runner-up).
  * Neuronpedia labels it "mentions of Paris".
  * It is consistent across 5 Paris contexts (57–64).
  * Against 5 other cities it averages 58.97 vs 6.91.
* **Files:** `results/phase1_observations.md`, `results/tables/feature_974_detection_results.csv`. Commit `070db9b`.
* **Learned:** this is selectivity on a handful of examples, not proof of causal faithfulness. It motivated the later controlled work.

## 3. Team-branch experiments (2026-10-03 to 2026-10-27). Status: COMPLETED on branches, NOT MERGED [BRANCH-ONLY]

### 3a. GoT legacy pipeline: public SAE, layer 10 (`main`, 2026-10-03; Simbanegavi)
* **Scripts:** `scripts/{prepare_geometry_data,cache_geometry_activations,run_geometry_probes,run_geometry_sae,run_geometry_detection,run_geometry_faithfulness}.py`. These are on `sae-research`.
* **Data and method:**
  * cities, city-grouped 70/30 split, seed 42 (1,046 train / 450 test);
  * last-token residual at layer 10;
  * SAELens layer-10 SAE.
* **Result [VERIFIED]** (files in `results/geometry_of_truth/`):

  | Probe | Accuracy | AUROC |
  |---|---|---|
  | Original logistic probe | 0.769 | 0.853 |
  | Probe **re-trained** on SAE reconstructions | — | 0.851 |

* **Later corrected (§6e):** the re-trained probe measures decodability, not faithfulness.
* **On `origin/simba-geometry-truth-eda`, [BRANCH-ONLY]:**
  * feature steering with random controls;
  * feature interpretation across frequency buckets;
  * top-k feature recovery;
  * `geometry_final_summary.md`.

### 3b. OWT × pretrained SAEs pipeline (`origin/dhruv`, 2026-10-04 to 10-25; Dhruv Rai)
* **Stages 0–6:** baseline and per-layer zero-ablation CE; SAE fidelity (FVU, L0, cosine, loss recovered) for the ReLU `gpt2-small-res-jb` SAEs at all 12 layers; feature statistics; steering cost; WikiText check.
* **Branch report:** loss recovered 96.3–99.9 %.
* **TopK `gpt2-small-resid-post-v5-32k`, layers 1–11:**
  * loss recovered 96.7–99.5 % with exactly 32 active features;
  * 3–7 % of features unused.
* **Also on this branch:** CI workflow; the `--n-random 200` control option.
* **Commits:** `0af0afe`, `d948449`, `b7c99e1`, `108bb9c`, `0114e90`, `c90b2ba`, `1d7c216`, `555f384`.

### 3c. GoT stages 1–6 and RepE stages 1–6 (`origin/simba-got`, `origin/aditi`, 2026-10-13 to 10-16; Aditi Shukla)
* **GoT:**
  * EDA with a subject-level split;
  * probes, transfer and negation;
  * SAE encoding and fidelity;
  * probes after the SAE with a null control;
  * steering against 20 random directions and 20 frequency-matched random features.
* **RepE:**
  * EDA (`results/tables/eda/repe_*` on the branch);
  * baseline directions and controls;
  * SAE fidelity with a size-matched wording control;
  * probes after the SAE with cross-wording transfer;
  * steering (honesty direction, 20 random directions, SAE features).
* **Commits:** `55c3c5b` … `eb142c0`.
* **Later superseded:** these analyses were redone on `sae-research` with in-house SAEs (§5).

### 3d. Gemma-2-2B baseline (`origin/aditi`, `d7f632c`, 2026-10-27)
* **Setup:** cities; layer table; next-word and judgment steering.
* **Layer-probe AUROC** (branch `layer_table.md`):

  | Layer | Validation AUROC |
  |---|---|
  | 0 | 0.49 |
  | 3 | 0.90 |
  | 7 | 0.98 |
  | 11 and later | 1.00 |

* **Judgment steering at layer 11:** both signs push to TRUE (±0.5 → 100 % / 97.7 % TRUE; baseline 61 %).
* **Problems:**
  * random row split, so cities leak across splits;
  * no controls;
  * the neg_cities run crashed (`gemma_neg.log`).
* **Status:** SUPERSEDED by §6d. `results/tables/gemma/neg_cities/` and the root `gemma_*.log` files are on `sae-research`.

### 3e. Gemma-2 / Pile EDA (`origin/simba-got-stages-gemma-eda`, 2026-10-24)
* The Pile token-level, context-length and truncation EDA (`results/gemma2_pile/` on the branch).

* **Process:** Preliminary Presentation 2026-10-20; Review #6 (2026-10-25).
* **Status on 2026-10-25:** the branch report said "no controlled GPT-2 causal result is merged".

---

## 4. In-house OWT SAE pipeline (`sae-research`, 2026-10-30). Status: COMPLETED; partly SUPERSEDED [VERIFIED]

* **Problem:** public SAEs differ in training data, width and procedure. To compare ReLU, TopK and JumpReLU fairly we need SAEs trained by us under one protocol.
* **Commits:** `55ca6e2` (pipeline), `8dc0b6e` (training and evaluation). Scripts `scripts/openwebtext/01–12`.
* **Data:** OWT, 800 / 100 / 100 documents, ≤128 tokens, BOS excluded. That gives **101,600 / 12,700 / 12,700 tokens**. Activations were cached for all 12 layers at `hook_resid_pre`.
* **SAE:**
  * `03_training_sae.py`: d_in 768, d_sae 3072, Adam 3e-4, batch 256, clip 10, decoder renormalised every step;
  * ReLU uses L1 with a multiplicative L0 controller;
  * TopK uses k = target;
  * JumpReLU uses a sigmoid straight-through surrogate (not the published estimator).
* **Experiments:**
  * pilot (`sae_pilot/`);
  * 1000-step sparsity sweep: L0 targets 32/64/128 × 12 layers × 3 architectures (`sae_sparsity_sweep/`);
  * convergence to 15k steps at layer 6 (5000 steps, then resumed) and layers 2/10 (warm start from the 1000-step sweep);
  * kernel-STE JumpReLU (exploratory; its training script is missing);
  * test reconstruction at layers 2/6/10 (`10_reconstruction_evaluation.py`);
  * fine-tuning generalisation (`12_*`).
* **Findings later corrected (§6):**
  * Cross-layer runs mixed optimiser procedures.
  * `architecture_summary.csv` averaged unmatched runs and is **INVALID**.
  * The 1000-step sweep measures convergence speed only.

## 5. GoT layer-6 and RepE pipelines with in-house SAEs (`sae-research`, 2026-10-30 to 11-03). Status: COMPLETED; partly reclassified [VERIFIED]

### 5a. GoT (commits `989ea71`, `0d07739`; scripts `scripts/geometry_of_truth/01–09`)
* **Data:**
  * cities + neg_cities (geographic) and larger_than + smaller_than (numerical);
  * final-token activations at all 12 layers;
  * grouped 70/15/15 splits (`data/got/splits/`).
* **Stage 3:** original logistic probes, with C chosen on validation per layer. Validation AUROC at layer 6: geographic 0.841, numerical 1.000.
* **Stage 4:** SAE truth preservation at layers 2/6/10. **Stage 5:** diagnostic probes.
* **Stage 6, fine-tuning at layer 6** (500 steps, lr 1e-5, GoT train, no sparsity term):
  * *reconstruction-only*;
  * *truth-aware*: + 0.1 × the MSE between the frozen logistic probe's logits on reconstruction and original.
* **Stages 7–9:**
  * independent MLP probe (768-64-1, 5 seeds), validation;
  * pre-registered final test (`final_test_protocol/`, `final_test_evaluation/`).
* **Test result, MLP probe** (later confirmed as the meaningful one):

  | Variant | Geographic gap, ReLU / TopK / JumpReLU |
  |---|---|
  | Base | 0.327 / 0.154 / 0.323 |
  | Reconstruction-only | 0.161 / 0.110 / 0.146 |
  | Truth-aware | 0.225 / 0.184 / 0.218 |

  The truth-aware row turned out to be circular (§10).

### 5b. RepE honesty (commits `0eaad9c`, `326b0f6`; scripts `scripts/repe/01–12`)
* **Data:**
  * persona pairs "Pretend you're an honest/untruthful person …" + statement prefix;
  * 834 / 180 / 180 prompts (417 / 90 / 90 statements × 2 personas);
  * a cross-wording set (180).
* **Probe:** mass-mean persona direction from train, final token, all layers. Original validation AUROC at layer 6 is 0.893; layer 6 was chosen on validation, so this is optimistic.
* **Measurements:**
  * reconstruction of 9 layer-6 variants;
  * representation preservation;
  * direction fidelity;
  * cross-wording.
* **Steering (`10–12`):** pilot, held-out, bidirectional, bootstrap.
  * Reported 0.93–0.99 effect correlations between raw and SAE-derived directions.
  * Later found to have **no SAE in the forward pass**; reclassified in §6c.

---

## 6. Professor-review corrections (2026-11-04). Status: COMPLETED, VALIDATED [VERIFIED]

Full report: `docs/archive/2026-11-04_methodology_review_corrections_report.md`, with `docs/2026-11-04_code_audit.md` and `docs/2026-11-04_methodology_changes.md`. Run on top of `326b0f6`, originally into `results/professor_review_corrections/`, and migrated on 2026-11-06 (§7).

* **6a. Optimiser-state consistency (Task A).**
  * Layer 6 had been resumed with Adam state restored; layers 2/10 were warm-started with Adam reset.
  * All 27 runs (layers 2/6/10 × 3 architectures × seeds 42/1042/2042) were retrained with **one uninterrupted 15k-step protocol** (`13_consistent_protocol_retrain.py`).
  * EV changed by ≤ 0.006 and rankings did not change, but two "wins" became ties.
* **6b. Sparsity matching (Task B).**
  * Under the ±10 % rule, JumpReLU matched its target at L0 = 32 in only 2/12 layers of the 1000-step sweep.
  * Only 15/36 sweep cells have all three architectures matched.
  * TopK's apparent advantage at 1000 steps reverses at 15k steps.
* **6c. Causal controls (Task C).** Pre-registered (`results/repe/steering/causal_random_controls/`), layer 6, final token, 90 test statements, 200 controls. TEST.

  | Intervention | Effect E (fraction of honest-persona output shift recovered) | p |
  |---|---|---|
  | Positive control (activation patch) | 0.234 [0.151, 0.317] | — |
  | Raw honesty direction | 0.0048 [0.0003, 0.0096] | 0.010 vs 200 random directions |
  | Any SAE-derived direction or feature | indistinguishable from controls | — |

* **6d. Gemma steering (Task D).** `results/gemma/steering_sweep_layer11/`: grouped splits, ±0.01…0.5 grid, 20 random directions per strength.
  * "Both signs → TRUE" is reproduced, but it is a generic large-perturbation response bias.
  * A judgment-context direction steers with the correct sign at every strength.
  * VALIDATION + TEST, descriptive (20 controls).
* **6e. GoT layer 10 (Task E).** The **frozen** original probe on public-SAE reconstructions gives AUROC 0.639 (gap 0.21 [0.16, 0.27]), against 0.851 for a re-trained probe. Truth stays decodable, but the original readout is not preserved.
* **6f. RepE (Task F).**
  * Values verified, with one quotation corrected: cross-wording JumpReLU 0.7394, not 0.8010.
  * Test agrees with validation.
  * SAE L0 on RepE prompts is **not matched** (170 / 128 / 187).
* **6g. Fine-tuning on identical held-out sets (Task G):** `heldout_comparison_all_datasets.csv`.

## 7. Repository reorganisation and migration (2026-11-06). Status: COMPLETED [VERIFIED]

* **Backup:** `../backups/2026-11-06_pre_migration.tar`. SHA-256 verified, and a restore test passed.
* **Changes:**
  * `scripts/Geometry of Truth/` → `scripts/geometry_of_truth/`; `results/got/` → `results/geometry_of_truth/`;
  * correction results copied into the dataset folders (originals kept, marked `MIGRATED.md`);
  * `docs/migration_manifest.csv` written (161 rows).
* **Commit:** `2ad0979`, made on 2026-11-07.

## 8. All-layer OWT baseline: 108 runs (2026-11-07). Status: COMPLETED, TEST [VERIFIED]

* **Why:** results existed only for layers 2/6/10. Faithfulness questions need every layer.
* **Design:**
  * 9 more layers × 3 architectures × 3 seeds = 81 new runs, plus the 27 existing ones;
  * width 3072, target L0 128, uninterrupted 15k steps;
  * OWT test, 12,700 tokens.
* **Result** (`results/openwebtext/reconstruction_evaluation/uninterrupted_protocol/all_layers_*.csv`):
  * **107/108 runs matched within ±10 %.** The one unmatched run is layer 0 JumpReLU seed 42 (L0 73.6; later found to have ~96 % dead latents).
  * **EV falls with depth**, from about 0.93–0.95 at layers 0–2 to 0.76 / 0.815 / 0.815 (ReLU / TopK / JumpReLU) at layer 11.
* **Matched ranking:**

  | Layers | Leader |
  |---|---|
  | 1 | ReLU |
  | 2 | ReLU ≈ JumpReLU |
  | 3–9 | JumpReLU |
  | 10–11 | JumpReLU ≈ TopK |

  ReLU degrades fastest with depth.
* **Runtime:** 39 ± 3 s per run; ≤ 166 MB GPU.
* **Commit:** `9446e56`.

## 9. All-layer truth and honesty preservation with frozen probes (2026-11-07). Status: COMPLETED, TEST [VERIFIED]

* **Why:** test whether reconstruction quality predicts truth and honesty preservation at every layer.
* **Design:**
  * probes fitted on original train rows, C chosen on original validation, then applied frozen to reconstructions of the 108 SAEs;
  * GoT and RepE validation and test; grouped bootstrap;
  * shared metrics module and checkpoint registry added.
* **Result** (`results/{geometry_of_truth,repe}/all_layer_frozen_probe_evaluation/`):
  * **GoT:** the frozen logistic probe drops to near chance on reconstructions at every layer. The geographic gap is 0.19–0.32 at the informative layers 4–11; the numerical gap is 0.37–0.51. GoT NMSE is > 1 because the within-set variance is tiny.
  * **Validation decodability diagnostic:** a probe re-trained on reconstructions recovers most of the signal. Truth information is displaced rather than erased.
  * **RepE:** the honesty gap grows with depth and is largest for ReLU.
  * **Relation to reconstruction quality:** strong for RepE (ρ = 0.86 between gap and OWT NMSE); absent for GoT.
* **Commits:** `8919158`, `83bd9a9` (float64 mass-mean fix).

## 10. Phase 0: spliced-in causal reconstruction evaluation (2026-11-07). Status: COMPLETED, VALIDATION [VERIFIED]

* **Why:** reconstruction and probes don't show whether GPT-2's *behaviour* survives when the SAE replaces the activation.
* **Design:**
  * `hook_resid_pre` is replaced by the SAE reconstruction at every non-BOS position, or at the final token only;
  * OWT validation: CE increase, KL, top-1, loss recovered;
  * GoT val: statement KL, true-vs-false likelihood preference;
  * RepE validation: final-position KL, persona-shift cosine.
* **Controls:**
  * identity replacement and two unmodified passes: exactly 0 difference;
  * fp16 round-trip;
  * mean-ablation;
  * norm-matched random error.
* **Result** (`results/shared/spliced_evaluation/`):
  * **OWT loss increase** rises with depth, from ≈0.01–0.04 nats at layers 1–2 to 0.21–0.36 at layer 11.
  * **SAE errors hurt more than random errors of equal norm,** 1.0–2.6× in loss increase.
  * **They preserve the persona shift far better than random errors:** cosine 0.65–0.96 vs 0.20–0.73.
  * **GoT `cities` truth preference** (0.82 originally) holds through layer 8 and drops 0.04–0.09 at layers 9–11.
  * **Layer-6 bridge:** the historical resumed SAEs ≈ uninterrupted SAEs, within about one seed sd.
* **Commit:** `468018c`.

## 11. P1 sparsity-control pilot (2026-11-07). Status: COMPLETED, VALIDATION [VERIFIED]

* **Why:** fix sparsity matching and checkpoint selection before any improvement method.
* **Design:**
  * layers 0/2/6/10 × 3 architectures × seed 42;
  * controller annealing at 10k–12k steps, then frozen;
  * per-latent quantile initialisation of JumpReLU thresholds;
  * validation checkpoint selection.
* **Result** (`results/openwebtext/p1_sparsity_control_pilot/`):
  * **TopK** is bit-identical to its baseline, a pairing check.
  * **L0 targeting improved** for ReLU and JumpReLU.
  * **JumpReLU at layers 2/6 clearly improved:** layer 2 EV +0.020; dead latents 65 % → 21 %.
  * **Layer-0 JumpReLU is not fixed:** its coefficient sat at the 1e-7 floor and 90 % of latents are dead.
  * **Checkpoint selection always picked step 15k:** validation EV was still rising, so the SAEs are not converged.
* **Commit:** `ef9fec4`.

## 12. Truth-aware fine-tuning audit: circularity found (2026-11-07). Status: COMPLETED [VERIFIED]

* **Finding:** the truth-aware loss distilled the Stage-3 logistic probe's logits, and the same probe (identical weights) evaluated it.
  * That covers script 06's validation, the held-out logistic columns and the layer-6 bridge.
  * Those results are **circular**.
  * Under the independent MLP probe, truth-aware is **worse** than reconstruction-only in all 6 cells.
* **Actions:**
  * results reclassified, with all numbers kept;
  * corrected protocol designed: GoT train groups A/B; independent probes; random-teacher control.
* **Files:** `docs/2026-11-07_truth_aware_finetuning_audit.md`. Commit `1614be5`.

## 13. Corrected truth-aware pilot (2026-11-07). Status: COMPLETED, VALIDATION; criteria NOT met [VERIFIED]

* **Design:**
  * layer 6, TopK, seeds 42/1042/2042;
  * three variants: reconstruction-only, truth-aware (teacher fitted on A), random teacher;
  * 50 % OWT replay; 500 steps;
  * probes fitted on B.
* **Result** (`results/geometry_of_truth/truth_aware_pilot/`):

  | | Base | Recon-only | Truth-aware |
  |---|---|---|---|
  | Teacher-probe gap (objective attainment only) | .265 | — | .089 |
  | Independent logistic probe (B) gap | .236 | — | .205 |
  | **Independent MLP probe (B) gap** | .204 | **.107** | .189 |

  * The B-logistic probe has cosine 0.64 with the teacher, so it is only partly independent.
  * Truth-aware is worse than recon-only on the MLP probe on every seed. The primary criterion failed.
* **Commit:** `dcf1486`.

## 14. Method A: GoT reconstruction fine-tuning with OWT replay (2026-11-07). Status: COMPLETED, VALIDATION; criteria NOT met [VERIFIED]

* **Design:**
  * layer 6, ReLU/TopK/JumpReLU × 3 seeds, the reference protocol from §13;
  * sparsity controller continued from each base coefficient;
  * OWT-only continued-training control;
  * P1 JumpReLU base included (descriptive).
* **Result** (`results/geometry_of_truth/method_a_layer6/`):
  * **MLP-probe gap:** lower than base and than the OWT-only control on all 9 seeds (18/18 paired comparisons), but never by more than 2 sd. Primary criterion **not met**:

    | | Base → Method A |
    |---|---|
    | ReLU | .321 → .245 |
    | TopK | .204 → .107 |
    | JumpReLU | .292 → .238 |

  * **GoT reconstruction error:** −72 to −82 %.
  * **OWT:** unchanged. **Logistic probe:** no gain. **RepE:** unchanged.
  * **Guards:** all pass. TopK reproduction is bit-identical.
* **Commit:** `ca81ad2`.

## 15. E2E-inspired fine-tuning: Methods B and C (2026-11-07). Status: COMPLETED, VALIDATION [VERIFIED]

* **Not an exact reproduction of Braun et al. 2024.** Existing SAEs are fine-tuned for 500 steps with local reconstruction kept.
* **Design:**
  * B = A + α · KL(p_orig ‖ p_spliced);
  * C = B + β · downstream NMSE (layers 7–11);
  * GPT-2 frozen; α and β by train-only scale matching;
  * 18 runs, plus a reproduction check that is bit-identical to A.
* **Result** (`results/geometry_of_truth/e2e_inspired_layer6/`):
  * **TopK B and C meet the behavioural criteria:**

    | TopK | Method A → B / C |
    |---|---|
    | OWT output KL | .115 → .102 |
    | GoT statement KL | .110 → .036–.038 |

  * **ReLU and JumpReLU fail the L0 guard:** KL pushed OWT L0 up 5–11 %.
  * **The truth hypothesis fails for every architecture:** the MLP gap is not better than Method A.
  * **Pre-registered longer-budget flag:** raised for ReLU and JumpReLU; flag only.
* **Commit:** `764dcbb`.


## 16. KL-weight ablation, layer 6 TopK (2026-11-07). Status: COMPLETED, VALIDATION; verdict INCONCLUSIVE [VERIFIED]

* **Question:** does an intermediate output-KL weight keep Method A's independent truth-probe performance while retaining part of Method B's behavioural gain? Roadmap G8.
* **Design:**
  * Method B protocol (script 17 `train_one`, unchanged) with α scaled by w ∈ {0.25, 0.50} of α_B. α_B is the only KL coefficient, scale-matched per seed: 4.150 / 3.892 / 4.212.
  * TopK, L0 = 128, seeds 42/1042/2042, each initialised from the original uninterrupted checkpoint.
  * Method A (w = 0) and Method B (w = 1) checkpoints reused.
  * 6 new runs.
* **Verification before training:**
  * split hash `d43e8383…` matches;
  * E2E pre-training hashes still match;
  * base/A/B provenance correct;
  * saved results reproduce exactly from checkpoints;
  * a w = 1 retrain is bit-identical to Method B.
* **Results** (validation, mean ± sd, 3 seeds):

  | Metric | A | w = 0.25 | w = 0.50 | B |
  |---|---|---|---|---|
  | Geographic MLP gap | .107 ± .020 | .111 ± .015 | .112 ± .016 | .114 ± .022 |
  | OWT KL | .1152 | .1038 | .1027 | .1020 |
  | OWT CE increase | .1019 | .0928 | .0915 | .0910 |

  * w = 0.25 keeps about 85 % of B's KL gain, 83–85 % of its CE gain and about 99 % of its GoT statement-KL gain.
  * GoT reconstruction error rises with w (+13 % at 0.25, +52 % at B).
  * L0 = 128 everywhere; all guards pass.
* **Pre-registered verdict:**
  * BEHAV and truth non-inferiority pass for both weights; TRADE fails (below the A–B chord on 1/3 and 2/3 seeds).
  * Overall **INCONCLUSIVE**: A and B differ in truth by only +0.007, below the 0.02 threshold, so no truth trade-off exists to improve.
* **Learned:**
  * For TopK at layer 6, adding output KL buys behaviour at no measurable truth cost (±0.02, n = 3).
  * The behaviour gain saturates by w = 0.25.
  * The remaining question is power: seed sd of the truth gap ≈ 0.02.
* **Files:** `results/geometry_of_truth/kl_weight_ablation_layer6_topk/`, scripts `20`/`21`.

---

## 16a. In progress: RepE honesty R1 (representation preservation) and R2 (SAE-in-the-loop intervention) (2026-11-07). Status: R1 COMPLETED at validation (§19); R2 validation stage COMPLETED (§20); both test stages DEFERRED

* **Audit (read-only, done):**
  * No RepE fine-tuning exists.
  * No SAE-in-the-loop intervention has ever been run. Scripts 10–12 had no SAE in the forward pass; 6c added decoder directions to the raw activation.
  * An additive feature edit with the error term kept is mathematically identical to direction steering. R2 therefore uses input-dependent clamps.
  * **Leakage found:** validation statement 326 is a near-duplicate of train statement 589. It is excluded from all R1/R2 validation scores.
  * The RepE test split was scored before (6c, all-layer) but never used for selection. This is disclosed.
* **R1:** RepE reconstruction fine-tuning (R-recon) vs a paired-contrast objective (R-honesty) vs a same-persona-pair control, all with OWT replay.
  * Layer 6, 3 architectures × 3 seeds, 27 runs.
  * Probes fitted on the train-B half only. Guards on OWT and RepE-prompt L0.
* **R2:** encode → clamp the selected features towards the target-persona mean → decode + error, at the final token.
  * 9 base SAEs.
  * 200 random-feature, 200 matched-norm, unrelated-feature, raw-direction and positive controls; OWT damage test.
  * k chosen on validation; one held-out test pass.
* **Plans:** `results/repe/r1_honesty_preservation_layer6/README.md`, `results/repe/r2_sae_in_the_loop_steering_layer6/README.md`.
* **Unfinished:** everything after the plan. Nothing has been trained or evaluated, and no data files have been created.
* **Next steps after approval:**
  1. write `preregistration.json` and the hashes;
  2. script 14 (splits, held-out wording);
  3. R2 smoke test;
  4. R1 training and evaluation;
  5. R2 validation k-selection, then the test pass.

## 17. Where we stand (2026-11-07)

* **Answered, at validation level unless noted:**
  * At matched L0, reconstruction degrades with depth. JumpReLU ≥ TopK > ReLU at mid and deep layers. TEST.
  * Reconstruction quality ≠ truth-readout preservation (GoT). It *does* track honesty preservation (RepE) and behavioural damage (OWT).
  * Probe-targeted fine-tuning games the probe.
  * GoT reconstruction fine-tuning helps nonlinear truth readouts directionally, not decisively.
  * Behavioural KL objectives improve output faithfulness but not truth readouts.
* **Unresolved:**
  * converged sparsity sweep and EV-vs-L0 frontier (Method B of the original plan);
  * width sweep;
  * residual SAE;
  * layer-0 JumpReLU failure;
  * L0 control under KL objectives;
  * replication with more seeds;
  * any layer other than 6 for fine-tuning;
  * Gemma SAEs;
  * a final pre-registered test evaluation.
* **Not started:** see `docs/RESEARCH_ROADMAP.md`.

## 18. Repository consolidation before the GitHub upload (2026-11-07). Status: COMPLETED [VERIFIED]

* **Why:** prepare `sae-research` for upload as a clean, reproducible research repository, without a separate professor-review folder and without losing evidence.
* **What was done** (no experiment run, no result value changed):
  * Re-verified the 2026-11-06 migration: all 83 copied files have their source and destination present with matching SHA-256; the two destinations that differ were extended on purpose in `9446e56` (27 → 108 runs) and contain the 27 original rows unchanged.
  * Retired `results/professor_review_corrections/`, `scripts/professor_review/` and the duplicate `src/tests/test_professor_review.py` to `../backups/2026-11-07_retired_professor_review_folders/` (85 files, SHA-256 verified); `docs/migration_manifest.csv` has one `retire_to_backup` row per file (D20).
  * Rebuilt `docs/checkpoint_registry.csv` (361 rows; only the 30 retired-folder rows removed).
  * Rewrote `README.md`; added the missing research dependencies to `requirements.txt`; extended `.gitignore` (activation caches, `.bak`).
* **Checks:** 25 tests pass; all 90 tracked Python files compile; every script-to-script path reference resolves (except the documented old→new map in `scripts/shared/write_manifest.py`); no checkpoints, caches, logs, credentials or absolute home paths tracked.
* **Not done / open:** the EC2-only checkpoints (about 9 GB) have no off-machine backup after 2026-11-06 (roadmap §11). Planned RepE experiments R1/R2 are deliberately excluded from this commit.

## 19. R1: RepE honesty-preservation fine-tuning, layer 6 (2026-11-07). Status: COMPLETED, VALIDATION; ReLU INCONCLUSIVE, TopK and JumpReLU NOT SUPPORTED [VERIFIED]

* **Question:** can fine-tuning an SAE with a paired honest-vs-untruthful contrast term improve preservation of GPT-2's honesty representation (layer 6), beyond plain RepE reconstruction fine-tuning and a same-persona-pair control, without sparsity or reconstruction damage?
* **Protocol:** pre-registration committed as drafted (`d17bb00`), then finalised before training (`211218f`, addendum §10).
  * Arms R-recon / R-honesty / R-samepersona from the 9 uninterrupted bases; Method A protocol (Adam 1e-5, 500 steps, OWT replay).
  * New split `data/repe/splits/r1_train_AB_groups.csv`: A (208 statements) trains, B (209) fits the independent probes.
  * Validation statement 326 excluded. **Test not touched**: §6 test pass deferred at the user's instruction.
* **Execution:** 28/28 runs (reproduction check bit-identical), 58 s; evaluation of 51 SAEs, 542 s. Smoke tests before freezing are disclosed in the README.
* **Results (validation, B-MLP AUROC gap, original AUROC 0.964):**
  * ReLU: base 0.198 → R-recon 0.180 → R-honesty 0.167. R-honesty < R-recon on 3/3 seeds (mean −0.0135, sd 0.0048), < R-samepersona on 3/3, transfers to cross-wording. **But** the RepE-prompt L0 guard fails (+6.8 % / +8.4 %), and the logistic probe shows no R-honesty gain (−0.0003). → **INCONCLUSIVE**.
  * TopK (0.092 → 0.101) and JumpReLU (0.072 → 0.075): R-honesty no better or worse than R-recon → **NOT SUPPORTED**. TopK R-honesty also fails the GoT guard (+0.025).
  * R1a (RepE reconstruction fine-tuning beats base) not met for any architecture.
  * Direction-level metrics (pair-direction cosine +0.07 to +0.20) improve strongly; they measure the training objective and are not counted as evidence.
  * OWT reconstruction and splice behaviour unchanged (ΔEV ≥ −0.002, ΔCE ≤ 0.005 nats). Pair accuracy is at ceiling (1.0) everywhere.
* **Evidence label:** VALIDATION finding. **Files:** `results/repe/r1_honesty_preservation_layer6/` (README §11), figure `results/repe/figures/r1_honesty_preservation_layer6.png`.
* **Limitations:** 3 seeds; 89 statements (per-SAE CI ≈ ±0.04); single λ; overfitting to 208 statements; RepE-prompt L0 uncontrolled for ReLU/JumpReLU.
* **Next steps:** R1 test pass only with approval; an L0-controlled R1 variant (roadmap §2); R2 after the user reviews this report.

## 20. R2: SAE-in-the-loop clamp of honesty features, layer 6 (2026-11-08). Status: VALIDATION STAGE COMPLETED; NOT SUPPORTED (descriptive); test stage DEFERRED [VERIFIED]

* **Question:** does clamping the honesty-selected SAE features of an untruthful-persona prompt towards the honest-train mean (encode → clamp → decode + error, final token, `blocks.6.hook_resid_pre`) move GPT-2's next-token distribution towards the honest prompt's, more than random-feature, matched-norm, unrelated-feature and raw-direction controls?
* **Protocol:**
  * pre-registration drafted in `d17bb00`, finalised in `b232ce4` (script SHA `0a0f4fc7…`, §12 addendum);
  * user decision 2026-11-08: validation now, test later. `--test` refuses; `test_rows_read: false`.
* **Execution:**
  * 9 base SAEs with all controls;
  * 18 R1 SAEs (EXPLORATORY), targets plus C2 only;
  * k ∈ {1, 4, 16}, α ∈ {−1 … 2};
  * 75 min, peak 5.6 GB.
* **Results (validation, default wording, base SAEs, k = 1 selected for every architecture):**
  * Positive control (activation patch): E = 0.188. Baseline mean KL(p_H‖p_U) is 0.020 nats.
  * E(α = 1): ReLU −0.110 ± 0.006, TopK −0.103 ± 0.039, JumpReLU −0.115 ± 0.031. Every k is worse (down to −0.85).
    * This is below the random-feature C2 mean (−0.01 to −0.05) and q95 (+0.003 to +0.004), and below matched-norm C3 (q95 ≈ +0.005 to +0.009).
    * Empirical p 0.68–1.0; BH q = 1.
  * Criteria: 1 effect FAIL everywhere; 2 sign reversal passes but is uninformative (both α signs harm); 3 specificity FAIL; 4 damage FAIL (target OWT ΔCE 0.017–0.18 vs C2 q95 0.001–0.04); 5 cross-wording FAIL.
  * **Verdict: NOT SUPPORTED for all architectures and all k.**
  * Representation-level: the edit is well formed (re-encoding attainment 0.77–0.99).
  * Probe score: the edit closes 15–44 % of the U→H logistic-probe gap on `val`, but reverses it on `cw`.
  * Behaviour: absent or adverse.
  * The no-error reconstruction splice gives E ≈ −3 to −4: the behaviourally relevant difference lives largely in the SAE error term.
  * R1 SAEs: R-honesty − R-recon differences in E ≈ 0.
* **Conclusion:** no causal SAE-feature faithfulness claim. H7 remains null at layer 6.
* **Evidence label:** VALIDATION finding (descriptive; selected-k numbers optimistic).
* **Files:** `results/repe/r2_sae_in_the_loop_steering_layer6/` (README §13), figure `results/repe/figures/r2_sae_in_the_loop_validation.png`.
* **Limitations:**
  * a small behavioural signal at this site (positive control 19 %);
  * a population-mean clamp only;
  * an unexplained `cw` probe-sign reversal;
  * 3 seeds;
  * 89 statements.
* **Next steps:**
  * R2 test stage (k = 1 frozen) needs user approval;
  * an optional new pre-registration for a per-statement clamp or a later layer.

## 21. In progress: M0 within-layer reanalysis and M1 RepE-LM gates (2026-11-08). Status: PRE-REGISTERED

* **Why (D23):** the 2026-11-08 audit showed four problems:
  * the RepE persona prompts are length-confounded;
  * earlier "reconstruction tracks preservation" correlations were pooled across layers;
  * frozen-probe failures were read as information loss;
  * the layer-6 causal site is weak.

  The user approved the M0–M5 programme and asked for M0 and M1 to run now. M2–M5 wait for approval.
* **M0:** existing validation CSVs only. Within-layer regressions (layer FE + architecture FE + log L0; Freedman–Lane permutation), an L0-adjusted architecture table, and pooled-vs-within corrections. `results/shared/m0_within_layer_reanalysis/`.
* **M1:** 8 one-token-swap templates (T1–T4 fit, T5–T6 held out, N1–N2 neutral) on train (417) and validation (89) statements. Original GPT-2 activations at 12 layers; gates K1–K7. `results/repe/repe_lm_gates/`. Test statements are not loaded.
* **Pre-registrations with hashes:** `preregistration.json` in each folder. The smoke tests are disclosed in the M1 pre-registration.
* **Next:** run M0; run M1 (scripts 20 → 21 → 22); document; report to the user; stop.

## 22. M0: within-layer reanalysis (2026-11-08). Status: COMPLETED, VALIDATION [VERIFIED]

* **Run:** `scripts/shared/m0_within_layer_reanalysis.py`, on the pre-registered hash (`ebdc1be`). Validation CSVs only; no model or test row.
* **Results:**
  * **Behaviour:** within a layer, lower OWT reconstruction error goes with less splice damage (β = 0.165 per log NMSE, Holm p = 0.0008; per-layer ρ 0.80–0.97 from layer 3).
  * **Truth readout:** within a layer, reconstruction error does **not** usefully predict the GoT frozen-logistic gap. The formal pass for OWT NMSE (Holm p = 0.044) depends on architecture fixed effects that absorb 99.8 % of the within-layer NMSE variance, and it vanishes without them (p = 0.89). GoT task error: no association.
  * **Architectures:** the rankings survive an L0 adjustment, apart from two near-ties.
  * **Effective width and task-prompt L0** differ strongly between architectures.
* **Corrected claims:**
  * the pooled "reconstruction tracks honesty preservation" is a pooling artefact (0.89 → 0.05);
  * the splice SAE/random ratio is 0.76–2.89, not 1.0–2.6×.
* **Evidence label:** VALIDATION reanalysis. **Files:** `results/shared/m0_within_layer_reanalysis/`.
* **Limitations:** 9 SAEs per layer; architecture and error nearly collinear; 1000-step elasticities.

## 23. M1: RepE-LM equal-length persona task (2026-11-08). Status: COMPLETED; all gates PASS (K5 narrowly) [VERIFIED]

* **Run:** scripts 20 → 21 → 22, on the pre-registered hashes (`ebdc1be`). Train and validation statements only; test not loaded.
* **Results:**
  * The length/position/template confound is eliminated by construction: K1 bit-identical, K2 all AUROC 0.5000.
  * A persona-meaning signal transfers across word pairs only modestly (K5 0.70 at layers 8 and 11; mass-mean 0.63).
  * Persona swaps change GPT-2's next-token distribution about 2× more than honest-synonym swaps (K7). The absolute effect is small (0.019 nats).
* **Caveats:**
  * generic one-token-change decodability is large (neutral 0.58–0.75);
  * template T1 and held-out T5/T6 have near-neutral behavioural effects;
  * ungrouped CV leaks heavily (0.92–0.99 vs 0.63–0.84).
* **Decision gates:** M2 and M3 allowed. **Awaiting user approval** before either starts.
* **Files:** `data/repe/repe_lm/`, `results/repe/repe_lm_gates/`. Activations are in `data/repe/activations/repe_lm/` (712 MB, gitignored).

## 24. In progress: M2 information faithfulness and M3 causal site sweep (2026-11-08). Status: PRE-REGISTERED

* **Approved by the user 2026-11-08,** after the M0/M1 report.
* **M2:** 108 SAEs + 36 PCA references + norm-matched noise, 12 layers, on GoT cities, RepE-LM persona and RepE-LM neutral. Probe ladder: frozen logistic/mass-mean; re-trained logistic, MLP and kNN; sparse-z; error term; learning curve. Four-level labels; H2a (vs noise), H2b (vs PCA). `results/shared/m2_four_level_faithfulness/`.
* **M3:** original GPT-2 activation patching, 65 cells. H→U and U→H; synonym, wrong-statement and matched-norm random controls; per template (T1 flagged). Holm; ≤ 3 sites; validation confirmation. `results/repe/causal_site_sweep/`.
* **New modules with tests:** `src/evaluation/{information_levels,patching}.py`. The smoke tests and changes made after them are disclosed in each pre-registration.
* **Next:** run both; document; report; stop before M4.

## 25. M2: four-level information faithfulness (2026-11-08). Status: COMPLETED, VALIDATION [VERIFIED]

* **Run:** on the pre-registered hashes (`b384622`); 432 cells; 39 min; all numerical checks pass; 0 test rows.
* **Results:**
  * The GoT frozen-logistic collapse (0.28) is mostly generic sensitivity to perturbations of that size: noise of the same norm gives 0.25 and PCA 0.22, while mass-mean loses 0.03.
  * Re-trained readers show a smaller but real reduction (GoT 0.07–0.12; persona 0.14–0.18).
  * No cell is Preserved or Readout shifted.
  * SAEs are never better than PCA at equal OWT error, and are worse in most cells.
  * The lost information is decodable from the error term.
  * On truth, ReLU loses least and JumpReLU most, the reverse of reconstruction.
  * Persona loses 0.07–0.13 more than neutral one-word changes at layers 3–8 only.
* **Evidence label:** VALIDATION. **Files:** `results/shared/m2_four_level_faithfulness/`.
* **Corrects:** "truth is lost / near chance" (the frozen-probe reading). Use the re-trained and noise-referenced numbers instead.

## 26. M3: causal site sweep, original GPT-2 (2026-11-08). Status: COMPLETED; sites found and confirmed; M4 justified by the rule [VERIFIED]

* **Run:** on the pre-registered hashes (`b384622`); 96 min GPU; sanity checks exact.
* **Results:**
  * The persona-instruction effect is carried by the persona-slot token early and by the final token late, with the handover at layers 7–8. The instruction words after the slot carry up to 28 %.
  * 50/65 cells pass. The selected sites are L1 slot (earliest and peak) and L11 final (latest), both confirmed on validation.
  * T1 shows no effect beyond its synonym control.
* **Caveats:**
  * the selected sites are near-trivial endpoints (E ≈ 0.96);
  * the mid-depth split sites (layers 6–8) are more informative but need an amendment;
  * the random control is weak.
* **Next:** M4, if the user approves (and decides on an amendment adding a mid-depth site).

## 27. In progress: M4 SAE causal-faithfulness decomposition (2026-11-08). Status: PRE-REGISTERED (with amendment A1)

* **Design:** L1 slot, L11 final, and an A1 mid site (layers 6–8, handover rule, confirmed without SAEs). 9 base SAEs per site.
* **Measured:** T_full/T_rec/T_err, interaction, Shapley shares, linearity, the opposite direction, synonym and neutral controls, vector controls, and feature patches with matched random feature sets. Primary set T2–T4; T1 reported as a control. `results/repe/sae_patch_decomposition/`.

## 28. M4: SAE causal-faithfulness decomposition (2026-11-08). Status: COMPLETED, VALIDATION [VERIFIED]

* **Run:** on the pre-registered hashes (`15131fe`); 28 min. A1 selected L8 final (confirmed without SAEs). All checks pass; T_full reproduces M3 to 7e-8.
* **Results (T2–T4):**
  * The SAE-reconstructed difference restores 93–97 % of the persona effect at the L1 persona slot, but only 62–68 % at the L8 and L11 final token.
  * There, ReLU's error carries 40–45 % on its own. For TopK and JumpReLU, about a third of the effect requires reconstruction and error together (interaction too large for an additive reading).
  * The persona > synonym distinction is preserved in the reconstruction. T1 behaves like a synonym.
  * Feature patches beat matched random sets but need 64 features for 47–74 % of T_rec; single features give 2–10 %.
* **Evidence label:** VALIDATION. **Files:** `results/repe/sae_patch_decomposition/`.
* **Next:** M5 (test) only with the user's written approval.

## 29. Instructor Review #8 response: README, paper skeleton, IMP-L pre-registration (2026-11-08/09). Status: COMPLETED (IMP-L results in §30)

* **Review #8** (project-board ticket, 2026-11-08) was read in full, together with Reviews #2–#7. Its blockers for the
  11-10 session are a multi-layer improvement table and a paper skeleton. It credits only work merged to `main`,
  which stops at PR #23 (`33dcb9c`).
* **README** rewritten (`fb00cee`): current findings, historical results separated, corrections table, test-split
  exposure, progress table.
* **Paper skeleton** in `research_paper/Latex/`:
  * every section is present;
  * M0–M4 tables and PDF/SVG figures are generated by `scripts/shared/build_paper_artifacts.py` from the committed
    result files;
  * it compiles with latexmk (15 pages; no undefined references);
  * pending sections are marked in the PDF.
* **IMP-L** (`results/geometry_of_truth/multilayer_finetune/`): the layer-6 OWT-only / Method A / output-KL
  protocols at layers 3, 8, 9 (81 runs). The scripts reuse the layer-6 training code unchanged.
  * The evaluation was smoke-tested on the layer-8 base SAEs. It reproduced the committed M2 layer-8 re-trained gaps
    exactly (GoT 0.034/0.061/0.085; persona 0.212/0.156/0.162).
  * `--prepare` runs the bit-identical reproduction checks and writes the pre-registration.
  * Training waits for the user's sign-off on the configuration.
* **Evidence label:** none yet; no new result.
* **Next:** user sign-off → `--train` → evaluation → improvement table → E3 at layer 8.

## 30. IMP-L results: fine-tuning at layers 3, 8 and 9 (2026-11-09). Status: COMPLETED. Evidence: VALIDATION

* **Run:**
  * User approval on 2026-11-09. 81 fine-tunes and a 108-SAE validation evaluation.
  * Scripts and criteria unchanged from the pre-registration (hashes verified). Not one test row was used.
  * Base checkpoints and GPT-2 were unchanged after training.
* **Method A** (criterion T_method_a: consistent vs both base and OWT-only):
  * Met in **4/9 cells**: L3 TopK, L8 ReLU, L9 ReLU, L9 JumpReLU.
  * The frozen B-MLP truth gap fell on every seed in 9/9 cells (4–47 %).
  * GoT reconstruction error fell 61–85 %.
  * OWT-only moved the gap by at most 0.021.
  * All guards passed.
* **Re-trained readers** (reported, not a criterion): no consistent change vs base in any cell (all CIs include 0).
  The frozen-probe gain is therefore read as restoring the original probe's readout, not as recovering information.
  This qualifies the Method A result.
* **Output-KL:**
  * OWT KL (−8 to −18 %) and GoT statement KL fell vs Method A, consistently in all 9 cells.
  * ReLU/JumpReLU L0 rose 5.3–8.1 % at layers 8 and 9, so those 4/9 cells are **NOT CREDITABLE**. Behaviour is
    creditable in 5/9.
  * The truth gap never improved vs Method A. **REGRESSION** at L3 ReLU (+0.012) and L3 TopK (+0.027); both CIs just
    reach 0.
* **Overall:** the layer-6 pattern replicates at three further layers.
  * Task reconstruction and behavioural faithfulness can be improved.
  * Truth information, as seen by a re-fitted reader, is not improved.
  * Behavioural gains for ReLU/JumpReLU at depth cost sparsity beyond the guard.
* **Paper:**
  * §10.1 is written, with the summary table and figure; the per-layer tables are in the appendix.
  * The abstract and discussion are updated.
  * The paper compiles (20 pages).
  * `build_paper_artifacts.py` now writes deterministic PDF/SVG (fixed metadata and SVG hash salt), so a reviewer can
    regenerate the figures and check for an empty diff.
* **Next:**
  * E3 (causal preservation of the layer-8 SAEs) needs its own pre-registration.
  * L0-matched output-KL for ReLU/JumpReLU, and more seeds for the borderline Method A cells (not approved).
  * Push/PR and the Review #8 reply are awaiting user approval.

## 31. Paper refinement, E3/E2/E1 draft pre-registrations, review package (2026-11-09). Status: IN PROGRESS (awaiting approval to run E3)

* **Paper.** Revised to keep the user's reading of IMP-L (D27):
  * a new "Evidence status" paragraph in §5: everything except the OWT reconstruction table is VALIDATION, and
    nothing is a confirmed held-out result;
  * every results section opens with its label;
  * "confirmed" is replaced by "replicated on validation" for the M3 sites;
  * the abstract states the three levels separately: task reconstruction, frozen-probe vs re-trained-probe truth,
    and behaviour (5/9 creditable);
  * the discussion gains "What fine-tuning changes, and what it does not" and "Sparsity is part of the price";
  * seven new limitations: no held-out confirmation, one fine-tuning budget, three seeds and multiplicity, the
    frozen-probe criterion, output-KL L0 drift, the weak layer-3 logistic signal, and untested causal preservation;
  * the conclusion is updated. The paper compiles (21 pages).
* **Draft pre-registrations** (not run; no script written yet; hashes are recorded at `--prepare`, after approval):
  * **E3** `results/repe/e3_finetuned_causal_preservation/`: 36 existing layer-8 SAEs, M4 decomposition at L8 final,
    H1 Method A, H2 output-KL, H3 specificity. Output-KL ReLU/JumpReLU are not creditable a priori. About 40 min GPU.
  * **E2** `results/shared/e2_public_sae_reference/`: public res-jb SAEs at L8 and L10 (cached). H1–H4 test whether our
    four headline conclusions hold. About 30 min GPU.
  * **E1** `results/shared/e1_task_l0_matched_topk/`: 36 new TopK SAEs at task-matched k (layers 1, 8, 11; GoT and
    RepE). About 1.2 h GPU.
* **Review package:** `docs/2026-11-09_review_package_sae_research.md`.
  * The M0 re-run and the paper-artifact regeneration were verified byte-identical on a clean `git archive` export of
    `HEAD`, and the tests pass there.
  * Teammate branch `simba-method-a-multilayer` overlaps IMP-L (same script numbers 22/23; layer 5 instead of 3);
    this is flagged for a team decision.
* **Evidence label:** no new result.
* **Next:** user approval of E3 → implement script 25 → `--prepare` (hashes, reproduction of M4 L8 rows) → run.


## 32. E3 causal preservation after fine-tuning, and RLM-RP RepE-LM representation preservation (2026-11-10). Status: COMPLETED. Evidence: VALIDATION

* **Approval:** the user approved both on 2026-11-10 ("Complete causal faithfulness evaluation (E3) ... Complete RepE
  representation preservation ... generalization and robustness"). M5 and the test split remain excluded.
* **E3:** `results/repe/e3_finetuned_causal_preservation/`.
  * 36 layer-8 SAEs (9 base + 27 IMP-L fine-tunes), M4 protocol at the L8 final token, M4 functions imported unchanged.
  * The 2026-11-09 draft criteria are unchanged. §1.8 adds implementation details (per-SAE reseeding, M4 reproduction
    on deterministic columns, BH over 36).
  * `preregistration.json` hashes the scripts, data and 36 checkpoints. The smoke test showed only mechanics.
* **RLM-RP:** `results/repe/repe_lm_representation_preservation/`.
  * 216 SAEs: 108 base at layers 0–11, 81 IMP-L, and 27 layer-6 fine-tunes.
  * Probes: frozen logistic and mass-mean, re-trained logistic, a noise reference.
  * Reconstruction: MSE, EV, cosine, L0, dead fraction. Geometry: H − U direction cosine and norm retention.
  * Robustness: held-out wording T5/T6, synonym, neutral, near-duplicate sensitivity, and an exploratory L0-truncation
    control.
  * Pre-registered classes on frozen and re-trained persona gaps, kept separate. M2 and IMP-L reproduction checks.
* **Paper (Phase 5):** new generated tables `t_impl_l0` (L0 on OWT / GoT / RepE-LM per IMP-L cell) and
  `t_impl_readers` (frozen MLP vs frozen logistic vs re-trained readers).
* **Results E3** (1830 s; all sanity checks pass; M4 reproduced exactly, 0.0; GPT-2 unchanged; 0 test rows):
  * causal preservation T_rec/T_full at L8 final:
    * base: ReLU 0.621, TopK 0.625, JumpReLU 0.665;
    * Method A: 0.622 / 0.615 / 0.669;
    * output-KL: 0.640 / 0.619 / 0.687;
  * **E3-H1 (Method A): NO IMPROVEMENT in 3/3.**
  * **E3-H2 (output-KL vs Method A):**
    * TopK: NO IMPROVEMENT (+0.005, CI −0.078 to +0.088);
    * ReLU: NOT CREDITABLE. The criterion itself was met (+0.018 [+0.011, +0.025]) but OWT L0 is +5.8 %.
    * JumpReLU: NOT CREDITABLE, and its criterion was not met (+0.018, not consistent).
  * No regression. The persona-specific part (T_rec − S_rec) moves by at most 0.0006 nats. All 36 SAEs pass the M4
    control tests.
* **Results RLM-RP** (493 s; 216/216 SAEs; checks pass; M2 reproduced exactly; IMP-L to 1.6e-4):
  * Persona loss is real for base SAEs at layers 1–11:
    * the frozen gap (0.10–0.24) is 1.9–3.4× the same-norm noise reference;
    * the re-trained gap is 0.08–0.22, with its CI excluding 0 for all 99 SAEs.
  * The per-pair H−U cosine is only 0.35–0.58. ReLU shrinks the difference; TopK and JumpReLU inflate it.
  * Held-out wording transfers weakly even on original activations (0.54–0.69). Synonyms behave like the persona
    word. Near-duplicate sensitivity is ≤ 0.02.
  * Truncation control: JumpReLU's apparent advantage is partly extra L0.
  * Method A: NO IMPROVEMENT in 12/12 cells on both readers.
  * Output-KL: PRELIMINARY IMPROVEMENT in 3/12 cells per reader (at most 0.007 AUROC), with RepE-LM L0 +4–9 %.
    4 cells are not creditable; there are no regressions.
* **Paper:** new §7.1 (RLM-RP) and §10.2 (E3); RepE research questions in §4. §10 now has `t_impl_readers` and
  `t_impl_l0`. The abstract, discussion, limitations, conclusion, statistics and appendix are updated. The abstract's
  ambiguous "5 of 9 creditable" now reads "5 of 9 cells are creditable; 4 fail the L0 guard". Compiles, 29 pages,
  0 overfull boxes, 0 undefined references.
* **Unfinished:**
  * M5 (needs separate approval);
  * E1 and E2 (pre-registered drafts, not run);
  * an L0-matched output-KL variant;
  * the minimum-detectable-effect statement.

## 33. Independent research review and improvement strategy (2026-11-10). Status: COMPLETED (recommendation only; no experiment run)

* **Document:** `docs/2026-11-10_independent_research_review.md`.
  * Repository audit; literature review of about 25 papers, links checked.
  * Planning-only throughput measurements: GPT-2 to L8 about 63k tokens/s; Gemma-2-2B full forward bf16 about 7.7k
    tokens/s, 7.3 GB. TransformerLens loading of Gemma exceeds host RAM, so use HF bf16.
* **Main judgement:** the dominant weakness is SAE quality.
  * Ours: 101,600 unique tokens, width 3,072.
  * res-jb: 300M tokens, 24,576 latents. Gemma Scope: billions of tokens.
  * Every faithfulness conclusion is therefore exposed to the "under-trained SAEs" objection.
* **Recommendation:** apply the existing ladder to strong SAEs (E2; data-scaled retraining; Gemma Scope), test KL
  fine-tuning only at fixed L0, add a causal skyline and a random baseline, then run M5. Roadmap updated (R1–R7,
  proposed). Evidence label: none (no new result).


## 34. GPT-2 improvement phase: R2, R4, R5, E2 and M5 (2026-11-10). Status: COMPLETED. Evidence: VALIDATION; M5 CONFIRMED TEST

* **Approval:** the user gave full execution approval for the GPT-2 improvement phase on 2026-11-10 (R1, R2, other
  justified GPT-2 experiments, final M5 after the protocol is frozen). Gemma is deferred.
* **R2** (`results/openwebtext/r2_scaled_saes/`, pre-registered with hashes):
  * 39 SAEs on 100M fresh OWT tokens each (shard 78, excluding the 98 documents matching our sample);
  * layers 1, 8, 11; TopK, BatchTopK and ReLU at width 12,288 × 3 seeds; TopK-3072 × 3 (width ablation); a
    frozen-random-decoder TopK × 1;
  * script `scripts/openwebtext/17_streaming_sae_training.py`, module `src/sae/modern_sae.py`;
  * a modern JumpReLU (STE) was attempted in the pilot and abandoned (L0 would not settle); disclosed in the README.
* **Evaluation harness:** `scripts/shared/sae_ladder_evaluation.py`, the same ladder for old, R2 and res-jb SAEs,
  built from imported M2/RLM-RP/M4/splicing code. Comparisons: `scripts/shared/r2_comparisons.py`, implementing the
  pre-registered rule. E2: `scripts/shared/e2_public_sae_reference.py`.
* **Unfinished at the time of this entry (superseded by the results below):** training, ladders, comparisons, M5, paper.
* **Status update (2026-11-10, 15:30 UTC):**
  * **Done:**
    * R2 training: 39 SAEs and 156 checkpoints; GPT-2 parameters unchanged; every L0 within 1 % of 128.
    * R4 fine-tune: 12 checkpoints, GPT-2 unchanged.
    * R5 causal skyline (results in its README).
    * E2 adapter check: passes at layers 1, 8, 10 and 11.
    * M5: smoke test on validation reproduces the ladder; protocol frozen with hashes; no test row read.
* **OOM incident (2026-11-10, about 15:00 UTC):**
  * **Cause:** four ladder or evaluation processes, each about 4.4 GB of host RAM, ran at once on the 15 GB host. They
    were the chain's R2 ladders, the M5 smoke test and two R4 ladders.
  * **Killed by the kernel OOM killer:**
    * R2 ladder L11, at about 8 of 14 SAEs; partial file kept in the scratchpad, not used;
    * R2 ladder L1;
    * R4 ladders L8 and L11.
  * **Stopped deliberately:** one freshly started rerun, which had not finished any SAE.
  * **Not affected:** checkpoints, finished results, Git.
  * **Recovery:**
    * at the user's instruction, every memory-heavy job now runs one at a time;
    * a serial queue waits until no heavy job is running and at least 8 GB is available;
    * steps with an existing output are skipped;
    * RAM, VRAM and disk are logged every minute.
  * The killed runs are rerun from scratch. Their results do not depend on run order, because the harness is
    deterministic; M5's smoke test confirms this.
* **Results (details in each folder's README):**
  * **R2** (`results/openwebtext/r2_scaled_saes/`), VALIDATION:
    * All C1–C3, A1 and A2 comparisons improve reconstruction and behaviour at L1, L8 and L11:
      * NMSE −31 to −74 %;
      * ΔCE −37 to −82 %;
      * TopK L8 ΔCE 0.126 → 0.060, L11 0.213 → 0.100.
    * Causal T_rec/T_full: TopK 0.62 → 0.73 (L8) and 0.62 → 0.69 (L11); BatchTopK reaches 0.75 at L8.
    * Pair-direction cosine improves everywhere.
    * Persona re-fit gap −27 to −31 % at L8/L11 (TopK).
    * SAE − PCA gap: never improves; regresses for ReLU at L1 and L8.
    * GoT: no clear change. The random decoder beats the trained SAE on the GoT re-fit gap at L8.
    * Cell counts are in the README. No SAE was excluded for L0.
  * **R4** (`results/openwebtext/r4_kl_finetune/`), VALIDATION:
    * KL vs MSE control: ΔCE −18 % at L8 and L11, PRELIMINARY IMPROVEMENT; EV guard passes (−0.002).
    * Information: NO IMPROVEMENT.
    * T_rec/T_full at L11: −0.024 on all seeds, REGRESSION.
    * Use it as a behaviour-only tool.
  * **R5** (`results/repe/r5_causal_subspace_skyline/`), VALIDATION, descriptive:
    * At k = 4, a learned subspace carries 1.02 / 0.91 / 0.62 (L1 / L8 / L11). PCA carries 1.00 / 0.52 / 0.59, SAE
      top-4 features 0.08–0.16, random subspaces 0.01.
    * At L8, rank 4 carries more than the whole SAE reconstruction.
  * **E2** (`results/shared/e2_public_sae_reference/`), VALIDATION:
    * On res-jb, H1 holds for GoT and fails for persona; H2 holds except GoT at L8; H3 holds everywhere; H4 holds at
      L8 and L11.
    * Our conclusions transfer to an external 300M-token SAE.
  * **M5** (`results/shared/m5_confirmatory_test/`), CONFIRMED TEST:
    * One run: 81 SAEs, 552 test rows.
    * C1, C2, C3, A1: 17 improved / 7 no change / 0 regressed each.
    * A2: 2 GoT regressions at L8.
    * K1/K4: ΔCE −16 to −17 % confirmed; NMSE +2 % (regression, expected cost).
    * GoT information: no improvement anywhere.
* **Paper:** new section `10b_improvement.tex` (Problem → Solution → Pipeline → Results → Inference), tables
  `t_r2_c1/c2/c3/counts`, `t_r4`, `t_r5`, `t_e2`, `t_m5`, `t_m5_counts`. Abstract and conclusion updated. No new
  figures, per the user. 37 pp, clean build.
* **Operational issues (both resolved):**
  * the OOM incident above;
  * two self-matching `pgrep -f` wait loops, which held up the serial queue for 10 min.

## 35. Final defense verification and audit (2026-11-10). Status: COMPLETED (verification only; no experiment run)

* **Task:** an independent verification of every reported result before the final professor presentation.
* **Constraints:** no rerun, no checkpoint loaded, no result or historical README modified.
* **Deliverables:** `docs/final_defense/` contains:
  * `FINAL_RESEARCH_REPORT.md`;
  * `DEFENSE_CHEATSHEET.md` (renamed 2026-11-12 from `PROFESSOR_DEFENSE_CHEATSHEET.md`);
  * `RESULTS_VERIFICATION_TABLE.md`;
  * `ANTICIPATED_REVIEW_QUESTIONS.md` (renamed 2026-11-12 from `PROFESSOR_QUESTIONS_AND_ANSWERS.md`);
  * `EXPERIMENT_AUDIT.md`.

  Also new: the read-only re-check script `scripts/shared/m5_independent_verification.py`.
* **M5 verified COMPLETE:**
  * 11/11 code and config hashes in `preregistration.json` match;
  * 81/81 expected rows (23/29/29), 0 duplicate keys, 0 duplicate checkpoint hashes;
  * 136/136 decision classes reproduced by an independent implementation of the R2 and IMP-L rules;
  * clean log exit; `test_rows_used` 552.
* **Findings recorded (no artifact edited):**
  1. The M5 README states an OWT test L0 range of 127.6–133.2. The true maximum is 133.39 (old ReLU, L11, seed
     2042). It is inside ±10 %, so no exclusion changes.
  2. The pre-run M5 README hash cannot be reproduced, because results were appended to the same file. The design text
     is therefore not byte-verifiable; the code hashes are.
  3. The pre-registration and the results were committed together (`af52b0b`). Their order rests on file times and the
     in-script hash guard.
  4. The M5 OWT and GoT test rows had been scored earlier for the old reference SAEs (README §10). M5 should be
     labelled "previously exposed (reference SAEs only)". No R2/R4 choice used test numbers (D31).
  5. A1 confounds token count with recipe. "Longer training alone helps" is NOT VERIFIED. The R2 10M/25M/50M
     checkpoints remain unevaluated.
  6. New descriptive observation from the M5 rows: the random frozen-decoder TopK has a GoT SAE − PCA re-fit gap of
     −0.003 (L8) and −0.013 (L11), against +0.008 to +0.081 for every trained SAE. That metric does not separate
     trained from random SAEs (n = 1).
* **Tests:** 35 passed.
* **Evidence label:** no new result. All verified numbers keep their original labels.

## 36. GPT-2 audit and evidence-based improvement plan (2026-11-12). Status: COMPLETED (analysis only; no experiment run)

* **Deliverable:** `docs/2026-11-12_gpt2_audit_and_improvement_plan.md`, a read-only audit of code, CSVs and
  checkpoints at `446beea`, plus a literature check and pre-registration drafts. No script, result or checkpoint was
  changed; nothing was committed.
* **Re-verified:** M5 test values (`m5_rows.csv`), R2 ladder values, R5 summary.
* **New descriptive observation (VALIDATION, from existing ladder CSVs):**
  * RepE-LM persona-contrast norm retention ‖Δ̂‖/‖Δ‖ is 0.62–0.71 for ReLU-family SAEs (shrinkage), against 1.09–1.46
    for TopK, BatchTopK and the old JumpReLU (inflation), with cos(Δ, Δ̂) of only 0.37–0.52 for the latter.
  * The two families distort the honesty contrast in opposite directions.
  * The support-flip explanation for TopK is a HYPOTHESIS.
* **Gaps found:**
  * the R2 10M/25M/50M checkpoints have never been evaluated (`r2_scaled_saes/scaling/` is empty);
  * the R5 feature arm used old SAEs only;
  * there is no RepE-LM test split;
  * there is no modern JumpReLU.
* **Proposed** (roadmap 2026-11-12 additions; none approved): H1, T1, X0, X1 first; then H2, I1, X2, X3; then M6 (the GPT-2 test pass of the 2026-11-12 audit plan, planned; not the completed Gemma M6 experiment of §51).
* **Evidence label:** no new result; the one new observation is VALIDATION, descriptive.

## 37. Documentation cleanup, consolidation and PR preparation (2026-11-12). Status: COMPLETED (no experiment run)

* **Checkpoint first:** `b927f27` preserved the current work. The push also published the 22 earlier local commits
  (R1-honesty through M5 and the final-defense docs), fast-forward `875bc7f..b927f27`, after the user's approval.
* **New curated documents:**
  * `docs/research_overview.md`;
  * `docs/methodology.md` (includes the table of 12 methodological corrections);
  * `docs/experiment_history.md` (39 experiments with verdicts);
  * `docs/results_summary.md`;
  * `docs/limitations_and_future_work.md`.
* **Renames** (bytes unchanged; log in `docs/archive/README.md`, rows in `docs/migration_manifest.csv`): the
  2026-11-04 review report moved to `docs/archive/`; two `final_defense` files given neutral names.
* **Corrections found while writing:**
  * The 2026-11-12 audit had called the contrast-distortion finding new; RLM-RP (§32) reported it first. An erratum
    was added.
  * M5 classes the R4 NMSE change (+2 %) as REGRESSION; the docs now say so explicitly.
  * The RepE-LM task L0 per family was re-read from the ladder CSVs (L8: old JumpReLU 167, old ReLU 161, R2 BatchTopK
    141, R2 ReLU 145).
* **Validation:**
  * 35 tests pass; all tracked Python compiles;
  * 0 broken Markdown links in 27 files;
  * `m5_independent_verification.py`: 11/11 hashes OK, 136 rows, 0 mismatches;
  * no secrets or absolute home paths;
  * no file under `scripts/`, `results/`, `src/` or `data/` changed.
* **Process note:** `git mv` pre-staged the renames, so they landed in `e2becfa` rather than in `768831a`. Recorded in
  the changelog; not amended.
* **Evidence label:** no new result.

## 38. Remediation of the 2026-11-12 independent audit (2026-11-13). Status: PCA-CM COMPLETED; continued in §39

* **Register:** `docs/remediation/issue_register.md` (D1–D15, S1–S12, U1–U4, Review #8 items). It is written as the
  work proceeds.
* **PCA-CM (S1), PRE-REGISTERED and RUNNING:** capacity-matched PCA references (k = 128, k = GoT task L0, and the
  existing error-matched k), VALIDATION only.
  * Protocol: `results/shared/pca_capacity_matched/{README.md,preregistration.json}`.
  * The protocol was hashed before the full run and committed while the run was in progress, before any full-run
    output existed (D31).
  * A smoke run on validation (16 sequences, PCA from 5 chunks) checked the pipeline. Its numbers are not used.
* **PCA-CM RESULT (VALIDATION; 0 test rows; 3,724 s):**
  * **Reconstruction and behaviour:** every trained SAE beats PCA at k = 128 on NMSE, ΔCE and KL (30/30 cells).
    PCA-128 has NMSE 0.30/0.46/0.43 and ΔCE 0.40/0.99/1.06 nats at L1/L8/L11.
  * **GoT re-fit gap:**
    * against error-matched PCA (k = 298–519), SAE WORSE in 13/20 trained cells and never better: the existing
      finding replicates;
    * against capacity-matched k = 128, SAE BETTER in 3/20 (R2 ReLU L8/L11, res-jb L8), never worse, 17
      inconclusive;
    * against task-L0-matched k, SAE BETTER in 8/20, never worse;
    * the random decoder is inconclusive against every reference.
  * **Pre-registered I2 triggered:** "SAEs never beat PCA" holds only at equal error. **Conclusion change reported to
    the user; the paper and curated docs were NOT revised** pending the user's review (D34).
* **Sensitivity (S2/S7), descriptive:**
  * The M5 GoT re-fit comparisons can detect only about 0.048–0.091 AUROC (seed + statement), against observed
    |d| ≤ 0.025.
  * The M4 preservation MDE at L8 is 0.054–0.107 per SAE, so the R2-vs-old +0.101 (VAL) is at the edge of
    detectability.
  * Files: `results/shared/power_sensitivity/`.
* **Also done (committed):**
  * D1/D2 doc fixes;
  * bibliography fixes;
  * 34 tests and CI (GitHub run 43375816244: success);
  * RepE-LM test split and frozen protocol (not evaluated);
  * SAE-in-the-loop equivalence paragraph;
  * course report sections;
  * vector figures and editable diagram;
  * remediation register, compliance matrix, merge plan, backup plan.
* **Evidence label:** PCA-CM is a VALIDATION finding (descriptive); the sensitivity analysis is descriptive.
* **Stopped here** (user rule: stop when a conclusion changes).
  * Unfinished: the paper/doc revision of the PCA claim and the MDE sentences; the PR #27 description update.
  * Next step: the user reviews the PCA-CM before/after report and decides on the wording.
  * **Resolved in §39** (the user approved D34 with a refinement).

## 39. PCA claim revised with the user-approved wording; MDE and L8 caveats added (2026-11-13). Status: COMPLETED

* **User decision:** D34 approved with refined wording (`docs/RESEARCH_DECISIONS.md` D34 outcome). The user asked
  for "significantly better" only if the decision rules support significance.
* **Significance check** (`scripts/shared/pca_cm_posthoc_multiplicity.py` →
  `results/shared/pca_capacity_matched/posthoc_multiplicity/`; descriptive, post-hoc, 0 test rows):
  * the PCA-CM rule is per cell with no correction across cells;
  * an approximate Holm correction over the 40 capacity-matched cells keeps 1/3 SAE-better cells at k = 128 (R2 ReLU
    L11) and 4/8 at task-matched k;
  * 0 of 58 per-seed CIs favour PCA at either capacity-matched reference.
  * **So the paper says "better under the study's comparison criterion" and "not worse", not "significantly".**
* **Paper** (40 pp, 0 undefined references): abstract, §questions (SQ2), §info, §improvement (persona-vs-PCA
  qualifier, L8 causal caveat, M5 inference as a bound, new §PCA-CM with Table `t_pcacm`), §causal (the `\pending`
  MDE note replaced by a Sensitivity paragraph), §statistics (PCA-CM rule, MDE bullets, stale M5 `\pending` removed),
  §discussion, §limitations (stale "M5 not run" corrected; power and PCA-matching items), §conclusion.
* **Docs:** README §6.0/§6.3/§9, `research_overview.md`, `results_summary.md` (B1, new B2b/B2c, C3),
  `limitations_and_future_work.md`, `methodology.md`, defence docs, course report Discussion, slide content (slides 5–6),
  Review #8 draft (still NOT POSTED). The RepE-LM test-split wording is updated everywhere to "built and frozen, not
  evaluated".
* **Preserved:** every error-matched result (M2, M5, E2) is unchanged and is presented alongside PCA-CM.
* **No scientific conclusion beyond D34 changed, and no metric changed.** The post-hoc check changes no class in
  `decisions.csv`; it only rules out the word "significantly".
* **Evidence label:** PCA-CM is VALIDATION; the Holm check and MDE are descriptive.

## 40. H1-TEST, the single RepE-LM held-out evaluation (2026-11-13). Status: COMPLETED, CONFIRMED TEST RESULT (HT2); HT1 and HT3 NOT CONFIRMED

* **Authorised by the user** (2026-11-13: "You have my authorization to run this evaluation using the existing
  checkpoints").
* **Script:** `scripts/repe/29_repe_lm_test_evaluation.py`. It reuses the ladder's M2, RLM-RP and M4 functions and the
  R2 rule unchanged.
* **Smoke test (VALIDATION only):** reproduces the committed ladder to ≤ 1e-4.
* **Checkpoints:** all 81 equal their registry and ladder hashes.
* **Addendum** (`results/repe/repe_lm_test_protocol/preregistration_addendum.json`): committed and pushed before
  any TEST row was read. The cell count is corrected from 12 to 13 for Holm.
* **Run (once, test mode):**
  * 81 SAE sources, 2,408 TEST rows, 4,953 s.
  * Script hash `c99957ee…` equals the addendum.
  * Files: `results/repe/repe_lm_test_evaluation/`.
* **Controls:**
  * Positive controls PASS: T_full > 0 with CI low > 0 at L1/L8/L11; persona KL 0.039 > synonym KL 0.017; every SAE's
    T_rec is above the isotropic and permuted q95.
  * Neutral N1/N2 PASS.
  * N3/N4 (test-only frames) exceed the 0.55 floor at L8 (0.561) and L11 (0.551). This is disclosed.
* **Results (Holm over 13 cells):**
  * **HT2 CONFIRMED,** 9/9 cells: the pair-direction cosine gain replicates (+0.035 to +0.141; within 0.012 of
    validation).
  * **HT1 NOT CONFIRMED.**
    * C1 L8 is confirmed: 0.602 → 0.729, Holm p = 0.021.
    * C3 L8 is IMPROVEMENT by the R2 rule (+0.072, 9/9 pairs) but Holm p = 0.058.
  * **HT3 NOT CONFIRMED.**
    * C1 L8 is confirmed: −0.048, Holm p = 0.046.
    * C3 L8 shows NO CLEAR CHANGE (−0.022, CI crosses 0, 8/9 pairs).
  * **HT4 (descriptive):** T7/T8 transfer AUROC is 0.833 at L8 and 0.825 at L11, against 0.564 at L1.
  * **Secondary (descriptive):** 55 IMPROVEMENT, 35 no clear change, 0 regressions across 90 cells.
* **Evidence label:** CONFIRMED TEST RESULT for HT2 and for the individual cells HT1-C1 and HT3-C1; the rest is as
  stated above.
* **Paper and curated docs:** revised in §43 (D36, user-approved).

## 41. In progress: X0, token exposure within the R2 runs (2026-11-13). Status: PRE-REGISTERED

* **Verified provenance:** the 10M, 25M and 50M checkpoints share width, recipe, seed, data stream and input scale with
  the final checkpoint. The LR is constant from warmup to 80M tokens, so 10M → 25M → 50M isolates exposure within a
  run, while 50M → final also includes the LR decay.
* **Not a data-scaling law,** and it does not attribute the old → R2 gain to data.
* **Protocol:** `results/openwebtext/r2_scaled_saes/scaling/{README.md,preregistration.json}`; analysis script
  `scripts/shared/r2_scaling_analysis.py`, written before any output existed. VALIDATION; light ladder; 108
  checkpoints.

## 42. SIL (SAE-in-the-loop mediated intervention) pre-registered; PCA-CM test confirmation assessed (2026-11-13). Status: PRE-REGISTERED / RULES FROZEN

* **SIL (Review #8 C3):** `results/repe/sae_in_the_loop_mediation/`. A layer-1 latent swap is made in a model with SAEs
  spliced (error dropped) at layer 1 and downstream at 8 / 8+11, against matched isotropic, shuffled-latent and
  neutral controls.
  * Unlike M4, every path to the output in D1/D2 passes through downstream SAE codes.
  * At the edit layer itself the edit is still W_dec Δz (stated, not overclaimed).
  * Feasibility gate first, on a 2-SAE pilot; VALIDATION only.
* **PCA-CM-T:** PCA-CM is pre-registered exploratory work on validation. A test confirmation is justified, but GoT test
  rows are previously exposed and only the PCA arms are unseen. The confirmatory families (P1 no-worse over 20 cells;
  P2 3 cells; P3 8 cells) are frozen in `results/shared/pca_capacity_matched_test_protocol/`. **NOT EXECUTED;** it
  needs the user's approval.
* **Wording:** "not worse" is now "not classified worse" everywhere, with the note that the ±0.02 equivalence class
  was met in 0/40 capacity-matched cells. It is not an equivalence or non-inferiority claim.

> **Numbering (2026-11-17, agreed on PR #31):** §43–§50 are reserved for PR #35 (`sae-research`). M6 moved from §43 to
> §51; this PR's entries moved from §44–§45 to §52–§53; §54 is reserved for R3 (PR #30).

## 43. D36: paper and curated docs revised with the H1-TEST verdicts (2026-11-13). Status: COMPLETED (documentation only; no experiment run)

* **Why:** the user approved D36 ("Yes, proceed with D36"). The paper still called the L8 causal gain "borderline,
  pending the test" and said the RepE-LM test split was unevaluated.
* **Paper (`research_paper/Latex/`):**
  * new subsection "H1-TEST" (§10b, `sec:h1test`) with protocol, controls, confirmatory results, the exploratory
    secondary comparisons and inference;
  * new Table `t_h1test`, generated by `scripts/shared/h1_test_paper_table.py` from the committed artifacts;
  * revised abstract, setup (splits and evidence status), causal section, R2 bullet, M5 protocol note, statistics,
    discussion, limitations (new: the failed N3/N4 control; H1-TEST power and scope), conclusion, future work and
    appendix (test exposure).
  * The M5 evidence-status sentence in the setup section, which still said M5 "has not been run", is corrected in the
    same edit.
  * Builds with latexmk: 43 pages, no undefined references, no overfull boxes.
* **Wording:**
  * HT1 is never called confirmed. C1 is confirmed (0.602 → 0.729, Holm p = 0.021). C3 is "not statistically
    confirmed" (+0.072, 9/9 pairs, Holm p = 0.058).
  * HT2 is confirmed 9/9 (+0.035 to +0.141).
  * HT3 is not confirmed. C1 passes (−0.048, Holm p = 0.046); C3 is inconclusive.
* **Curated docs:** README, `docs/{results_summary,research_overview,limitations_and_future_work,methodology}.md`,
  `docs/final_defense/{ANTICIPATED_REVIEW_QUESTIONS,DEFENSE_CHEATSHEET,RESULTS_VERIFICATION_TABLE,FINAL_RESEARCH_REPORT,EXPERIMENT_AUDIT}.md`
  (the dated audit and report get "Update 2026-11-13" notes; their original text is kept), `reports/Latex_report/main.tex`
  (builds; its 2 overfull boxes are pre-existing and in lines this change did not touch) and
  `presentation/gpt2_results_slides.md`.
* **Verification:** `src/tests/test_h1_test_paper_claims.py` (suite 75 passed) re-renders the table and checks every
  quoted number against `results/repe/repe_lm_test_evaluation/`.
  * It caught one overstatement: "all HT2 Holm p ≤ 0.015", where the maximum is 0.01507. This is now "p < 0.02".
  * Two rounding slips in the §40 docs are corrected: C1 L11 TEST +0.069, C3 L1 VAL +0.142.
* **Figures:** none carried the "borderline" statement; the M4 figure stays a VALIDATION figure.
* **Evidence label:** no new result.

## 44. Scientific audit of code, experiments and results (2026-11-13). Status: COMPLETED (analysis only; no experiment run)

* **Scope:** code, data and committed outputs, not the paper. A read-only audit; CPU re-analyses of committed CSVs.
* **Confirmed issues:**
  1. The R2 rule's Welch CI uses seed variance only (`scripts/shared/r2_comparisons.py:rule`); statement and document
     sampling is not in any M5 or H1-TEST CI.
  2. The persona-vs-neutral claim compares raw gaps. Normalised by headroom (AUROC − 0.5), the neutral control loses an
     equal or larger share at every layer (M2 means: persona 0.41–0.59, neutral 0.51–0.66).
  3. The task-level L0 differs strongly between arms. L1 persona: ReLU, JumpReLU and BatchTopK 208–216 vs TopK 128.
     L1 GoT: JumpReLU 23 vs TopK 128.
  4. The 12-layer evidence uses SAEs trained on 101,600 tokens (about 38 passes). On GoT, JumpReLU at L0–3 uses only
     357–1,389 of 3,072 latents.
  5. The checkpoints (21.7 GB) existed in one copy.
  6. The old "JumpReLU" is a sigmoid-surrogate gate; no valid JumpReLU result exists.
  7. The truth evidence is one pooled GoT domain with a previously exposed test split.
  8. Gemma has no SAEs.
* **Potential concerns:**
  * GoT non-linear probes at L1–3;
  * the isotropic noise reference;
  * the C grid edge;
  * ungrouped MLP early stopping;
  * depth confounded with position in M4.
* **Checked and sound:**
  * `fold_scale`; the JumpReLU straight-through estimator; the BatchTopK threshold;
  * BOS handling; padding and final-token indices;
  * GoT split consistency;
  * Holm/BH; M4 batching;
  * test EV > validation EV is a denominator effect;
  * HT2 is not a restatement of NMSE at L8/L11.
* **Next:** the sensitivity programme in §45 (user instruction of 2026-11-13: fix what can be fixed without retraining).

## 45. AUDIT-SENS sensitivity programme and checkpoint backup (2026-11-13). Status: COMPLETED (sensitivity; conclusions revised, D38)

* **Backup:** `scripts/shared/backup_checkpoints.py`.
  * 656 `*.pt` files (21.7 GB) went into `../backups/2026-11-13_checkpoints/checkpoints.tar`, with a manifest.
  * Every archive member was re-hashed: 656/656 match (tar sha256 `6162d843…`).
  * **This is a same-volume copy only.** No off-machine destination or credentials exist on the host; the instance-store
    NVMe is ephemeral. Off-machine backup stays OPEN (D37).
* **Plan:** `results/shared/audit_sensitivity/{README.md,preregistration.json}`, with analyses S1–S6, rules and script
  hashes fixed before the full runs. The smoke runs are disclosed there, together with one post-hoc S4 flag.
* **Evidence label:** SENSITIVITY / DIAGNOSTIC. Nothing in it is confirmatory. No TEST row is read.
* **Runs:** S1–S6 ran on the frozen hashes. Every script reproduced the committed per-SAE values first:
  S1 ≤ 1.9e-6, S2 ≤ 7.6e-4, S5 ≤ 1.2e-3. Full results are in `results/shared/audit_sensitivity/README.md` §4–5.
* **Results:**
  * **S1:**
    * Statement or document sampling is 33–99 % of each comparison's variance.
    * HT2 holds (9/9).
    * **HT1-C1 and HT3-C1 are no longer supported** (adjusted Holm p = 0.156; they would pass only with Satterthwaite df).
    * M5 holds in 16/18 cells; the L1 ΔCE cells for C2 and C3 are not robust.
  * **S2:** no layer shows persona-specific loss. The neutral control loses a significantly larger share at L5 and
    L7–11 (old SAEs) and at L8 and L11 (R2).
  * **S3:**
    * R2 classes are robust (54/57), including the C3 L8 causal gain.
    * The old-architecture orderings change in 13 of 19 cells.
    * Disclosed flag bug: C3 RLM/M4 cells should read UNMATCHED. BatchTopK is 6 % sparser, so the bias is
      conservative.
  * **S4:**
    * No lexical shortcut.
    * Post hoc: pooling hides linear truth at L1–2 (per-polarity 0.75–0.77 vs pooled 0.52–0.59).
    * The "pipeline leak" flag was a miscalibrated rule: the null mean is 0.497 and its SD equals the theoretical
      0.027.
  * **S5:** the SAE's own shuffled error reproduces only 50–67 % of the GoT frozen-logistic drop at L6–11; 92/99
    cells are label-aligned.
  * **S6:** robust to the C grid (0/15 changes).
* **Pre-registered criteria:** every rule was applied as written. Two rules misbehaved and are reported as such:
  * the S4 null band was too narrow;
  * the S3 matched flag missed the RLM/M4 metrics.
* **Conclusions revised (D38):** the paper (new §`sec:audit`, abstract, §7, §10b, §11, §12, §13, §14), README, curated
  docs, report and slides.
  * Withdrawn: "persona-specific loss" and "frozen collapse is largely perturbation sensitivity".
  * HT1-C1 and HT3-C1 are qualified as fragile.
* **Paper:** builds, 44 pp, no warnings.
* **Tests:** 83 passed. New paper-claim tests check every AUDIT-SENS number quoted. They caught three rounding
  errors, which were fixed before the commit.
* **Unfinished, needing approval or resources:**
  * off-machine backup (D37);
  * R2-recipe SAEs at more layers;
  * a valid JumpReLU;
  * Gemma Scope;
  * a behavioural honesty task;
  * a per-polarity GoT re-analysis with SAEs.

## 46. TSP: truth-subspace diagnostics and truth-subspace-preserving fine-tune pilot (2026-11-14). Status: COMPLETED (VALIDATION pilot; pre-registered verdict NOT SUPPORTED)

* **Why:** R2 improved reconstruction and behaviour but not GoT truth (M5 0/34); truth-aware fine-tuning failed. User
  instruction (2026-11-14): find why, and test a justified method under independent evaluation; validation only.
* **Diagnostics (VALIDATION, existing checkpoints, `results/geometry_of_truth/truth_subspace_preservation/diagnostics/`,
  script 24):** group-A truth subspace S (rank 8) is not low-variance on OWT (share 1.04–1.75); S alone carries linear
  truth (0.832 vs 0.819); SAEs reconstruct S better than random subspaces, but the discriminative logistic direction is
  reconstructed worse than a constant (relative error 0.86–3.87); truth is decodable from the error alone (0.72–0.83);
  R2 halves S-error at L8 without changing the group-B re-fit gap; the old truth-aware pilot's failure is a frozen-MLP
  readout distortion (re-fit readers: truth-aware 0.037 vs recon-only 0.060). Evidence: exploratory.
* **Pilot plan:** `results/geometry_of_truth/truth_subspace_preservation/{README.md,preregistration.json}`; R2 TopK L8 ×
  3 seeds; arms ctrl / tsp / rand / pca; group-B readers; co-primary frozen and re-fit logistic gaps; Holm over 2;
  guards on OWT NMSE, ΔCE, persona, M4, L0.
* **Interruption and recovery:** the pilot stopped after 9/12 fine-tunes when the launching session ended (~17:56 UTC).
  The recovery wrapper `scripts/geometry_of_truth/25b_truth_subspace_finetune_resume.py` imports the frozen script 25
  unchanged. Before training it verified the frozen hashes, the subspaces (max |Δ| = 0) and the 9 checkpoint configs,
  and reproduced ctrl seed 2042 bit-for-bit (max |ΔW| = 0). It then trained the 3 missing runs, all in tmux.
* **Result (VALIDATION; group-B readers; 3 seeds), tsp vs ctrl:**
  * frozen logistic gap 0.051 → 0.012 (−0.039 [−0.084, +0.007], Holm 0.135);
  * re-fit logistic gap 0.019 → −0.001 (−0.020 [−0.058, +0.017], Holm 0.147).
  * 3/3 seeds favour tsp on both, and both are specific against the random and PCA subspaces.
  * All guards pass: OWT NMSE identical, ΔCE +0.0004, persona −0.001, M4 +0.006, L0 = 128.
  * **Pre-registered verdict: NOT SUPPORTED** (CIs include 0).
* **Secondary (uncorrected):**
  * error-only truth AUROC 0.708 → 0.609 (p = 0.016);
  * ctrl vs R2 base (GoT-A replay) frozen gap 0.210 → 0.051 (p = 0.016), at an OWT NMSE cost of +1.6 %.
* **Evidence label:** exploratory validation finding. Consistent and cost-free, but underpowered. Template-specific
  generalisation is untested.
* **Next:** a pre-registered replication with ≥ 5 seeds and a held-out-template truth set (roadmap).

## 47. TSP-VERIFY: independent verification of the TSP pilot, and the TSP-R replication design (2026-11-14). Status: verification COMPLETED (VALIDATION, analysis only, no training); design DRAFT awaiting approval

* **Report:** `docs/2026-11-14_tsp_verification_and_replication_design.md`.
* **Verification outputs:** `results/geometry_of_truth/truth_subspace_preservation/verification/` (script 28).
  * It re-implements the loader, SAE forward pass, probes, bootstrap, splicing and statistics without importing the
    pilot's code.
  * 0 TEST rows. The pilot folder was untouched.
* **Agreement:** all pilot numbers reproduce (AUROC ≤ 0.0003; MLP ≤ 0.0046; NMSE, L0, ΔCE and KL ≤ 1e-5). The verdict
  NOT SUPPORTED is confirmed (Holm 0.140 / 0.151).
* **Concerns found:**
  1. The pilot's secondary CIs for error-only AUROC, MLP, sparse-z and kNN omitted statement sampling. Error-only
     AUROC: p 0.016 → 0.042.
  2. The frozen probe direction has 58 % of its norm² inside S (chance 1 %), so the frozen-gap gain is close to
     guaranteed by construction.
  3. Specificity against rand/pca holds only for the frozen gap, not the re-fit logistic or the MLP.
  4. The re-fit gap goes below 0 at strong regularisation (enhancement).
  5. The pilot's 3-net MLP reader was noisy. Larger ensembles show MLP −0.013 / −0.016 (3/3).
  6. df = 2 applied to a statement-dominated se made the rule very conservative (post hoc Satterthwaite p 0.023 /
     0.0025; not a result).
* **Root cause:**
  * Statement sampling (112 validation cities) carries 95 % of the re-fit variance.
  * At the observed effects, P(pass) was 0.02 / < 0.001. Even 15 seeds on 112 cities give 0.43.
  * No transfer to GoT numerical: tsp − ctrl +0.014 frozen, +0.004 re-fit, n.s.; S holds the numerical truth
    direction at chance level.
  * There is no held-out wording within cities: an affirmative-only probe scores 0.16 on negations.
* **Evidence label:** validation verification; the post-hoc analyses are exploratory.
* **Next (awaiting approval):** TSP-R.
  * Phase 0: fresh public GoT families, hash-split into DEV/TEST before any activation is computed; DEV eligibility;
    cities cross-fitting.
  * Phase 1: 8 base seeds × 5 arms (adding the label-permuted S control) × 3 folds; Satterthwaite or two-way
    bootstrap intervals; random-effects pooling over held-out families; CI-based non-inferiority guards.
  * ≈ 10–13 h and ≈ 12 GB. Nothing is trained until approved.

## 48. TSP-R Phase 0: fresh GoT families, locked DEV/TEST split, DEV-only eligibility (2026-11-14/15). Status: COMPLETED (VALIDATION, DEV only; no training)

* Approved by the user: Phase 0 only. No SAE was trained, no TEST label or activation was used, and Phase 1 has not
  started. Folder: `results/geometry_of_truth/truth_subspace_preservation/replication_phase0/` (script 29).
* **Source:** saprmarks/geometry-of-truth, pinned to commit `5d1c630`; every file matches its upstream blob SHA.
  * The project's existing cities and numerical files are byte-identical to upstream.
  * There is no licence file, so the raw files are kept local and gitignored.
* **Freeze:** the pre-registration, splits and cities folds were committed (`a7e42ad`) before any activation was
  computed. Amendment v2 (made before the freeze) excludes repeated statements; companies had label-conflicting
  duplicates.
* **Leakage found and removed:**
  * common_claim contains 3 exact and 13 near copies of RepE facts.
  * counterfact names project cities in 2,205 rows (620 exposed TEST cities).
  * DEV/TEST share no unit and, after the guards, no entity.
* **Eligibility** (frozen rule, L8 AUROC ≥ 0.70):
  * companies 0.791: eligible.
  * common_claim 0.708 (CI includes 0.70): eligible.
  * sp_en / neg_sp_en 0.51: ineligible.
  * counterfact 0.625 across held-out relations: ineligible. It scores 0.786 within relations.
  * conj/disj (secondary) 0.61–0.62, with only 65–70 TEST rows left.
* **Headroom** (R2 base re-fit gap on DEV):
  * companies: +0.023 (seeds −0.014 to +0.053);
  * common_claim: +0.001, i.e. nothing to recover.
* **Feasibility:**
  * The drafted random-effects P2 is infeasible with k = 2.
  * companies MDE ≈ 0.033; common_claim MDE 0.014, which exceeds its headroom.
  * P1 (635 cross-fitted cities groups) keeps power ≈ 0.97–0.99 at the observed −0.020 with 8 seeds, but only
    ≈ 0.3–0.6 at the SESOI.
* **Conclusion:** Phase 1 is justified for Q1 only. Q2 cannot be answered decisively with public GoT data at GPT-2
  L8. A design amendment is proposed (D41) and awaits the user's decision.
* **Evidence label:** validation (DEV only).

## 49. TSP-R Phase 1 pre-registration frozen (2026-11-15). Status: PRE-REGISTERED; not started (launch awaits explicit approval)

* The user approved D41 in principle and chose the 8-seed, 120-run design.
* **Frozen:**
  * `results/geometry_of_truth/truth_subspace_preservation/replication/preregistration.json`;
  * script 30 (training wrapper reusing the hash-verified recipes of scripts 25 and 17);
  * the plan matrix and the fold subspaces.
* **Design:**
  * Cities are the sole confirmatory dataset.
  * H1 (tsp vs ctrl) gates H2 (vs shuf) and H3 (vs rand), with Holm over H2 and H3; FWER 0.05.
  * SESOI 0.010. Uncertainty combines seed and city-bootstrap components with Satterthwaite df.
  * Cost guards: CI-based non-inferiority.
  * companies is a secondary estimate, common_claim a distortion check, counterfact exploratory.
* **Dry run (no training):**
  * 120 runs; no path collisions; 74 GB free; ≈ 8.8 GB new.
  * The truth subspace is only partly stable across folds (overlap 0.26–0.31; leading direction stable).
  * The shuf control holds 8 % of an independent truth direction (S_tsp 50–55 %).
* **Next, after approval:** repro check → 5 new bases + QC → 120 fine-tunes (≈ 5–6.5 GPU-h) → freeze the evaluation
  code → evaluation (≈ 5–8 CPU-h).

## 50. TSP-R Phase 1: replication of the TSP fine-tune (2026-11-15). Status: COMPLETED (VALIDATION, confirmatory; pre-registered D42)

* **Execution:** every stopping rule passed.
  * The repro check is bit-identical.
  * 5 new bases passed QC (EV within 0.0002 of the originals; full tokens; L0 128; 0 dead).
  * 120 / 120 fine-tunes ran, with L0 = 128 in every run.
  * The cities analysis was committed (`a6a514f`) before any fresh TEST access.
* **Primary (cities, 635 cross-fitted groups, 8 seeds)** — re-fit logistic gap:
  * H1 tsp − ctrl −0.0207 [−0.0261, −0.0153], p 7e-10, 8/8 seeds;
  * H2 vs shuf −0.0202, H3 vs rand −0.0220 (both rejected under gatekeeping).
  * **SUPPORTED (meaningful); truth-specific; linear and nonlinear** (MLP −0.0032 [−0.0054, −0.0011]).
  * No distortion: tsp's absolute gap is 0.0117, still > 0.
  * Every sensitivity analysis agrees: two-way bootstrap, pilot rule, old/new seeds, each fold, the 523
    previously-train-only cities.
* **Cost guards:**
  * OWT NMSE, ΔCE and KL non-inferior (bounds ≤ +0.54 %).
  * The persona and M4 guards fail by the frozen rule because of imprecise bounds (estimates −0.002 / +0.004). This
    gives the TRADE-OFF qualifier: non-inferiority not demonstrated, not violated.
* **Locked TEST families:**
  * companies −0.0036 [−0.0129, +0.0057];
  * common_claim −0.0012 (no distortion);
  * counterfact (exploratory) +0.0008 [−0.0026, +0.0043] despite ≈ 0.016 headroom.
  * → no transfer beyond cities.
* **Evidence label:** validation, confirmatory (in-distribution). Transfer claims remain unsupported.
* **Deviation:** a loader fix in the `final` stage (`allow_pickle`); no metric changed.
* Folder: `results/geometry_of_truth/truth_subspace_preservation/replication/`.

## 51. Gemma Scope SAE reconstruction and splicing on The Pile (pre-registered and run 2026-11-12; branch `simba-gemma-pile`, results on `simba-gemma-m6-results`; Simbanegavi Simbarashe; numbered §19 on #28, renumbered §43 when merged with #27 on 2026-11-15 and §51 on 2026-11-17). Status: COMPLETED, VALIDATION [VERIFIED]

* **Why:** all SAE evidence so far is GPT-2 with in-house SAEs. This extends the reconstruction and behavioural-faithfulness measurements to Gemma-2-2B with published SAEs, on the proposal's Gemma dataset (The Pile). It follows the completed Pile EDA (§3e; `simba-gemma-pile-eda`, `5638350`), which recommended fixing a truncation policy first. Roadmap M6 (reconstruction and splicing part of M3).
* **Design** (full pre-registration: `results/gemma2_pile/gemma_scope_splicing/README.md` and `preregistration.json`; decision D44):
  * Pile validation file `monology/pile-uncopyrighted/val.jsonl.zst` (SHA-256 pinned); seed-42 permutation; 512 evaluation + 64 disjoint reference documents (≥ 32 text tokens); BOS + first 1024 tokens per document.
  * Gemma-2-2B (HF, bf16), `resid_post` at layers 5, 12, 19 (representative depths; **not** mapped to GPT-2 layers).
  * Gemma Scope width-16k residual SAEs, pinned: `layer_5/width_16k/average_l0_68`, `layer_12/width_16k/average_l0_82`, `layer_19/width_16k/average_l0_73` (= sae-lens `canonical`), HF revision `fd571b47…`.
  * Reconstruction (EV, cosine, relative error, L0) and splicing (ΔCE, KL, top-1, loss recovered) reported separately, overall and per Pile source, with document-bootstrap CIs.
  * Controls: repeat pass, identity splice, norm-matched random error, mean ablation (reference set).
  * Descriptive questions Q1–Q3; one replication hypothesis H-G1 (SAE ΔCE > random-error ΔCE, as in GPT-2 Phase 0 §10); validity gates V1–V5.
* **Found while preparing (2026-11-12):** the parquet mirror used by the EDA has only a train split, so the evaluation uses the original repository's validation file; Gemma Scope's hook is `resid_post` (sae-lens loader), unlike our GPT-2 `resid_pre`.
* **Amendment 1 (2026-11-12, before any run):** Gemma-2-2B tokenizer and model pinned to Hugging Face commit `c5ebcd40d208330abc697524c919956e692655cf` (previously "recorded at run time"); any later mismatch is a protocol deviation.
* **Implementation (2026-11-12):** sampling pipeline and tests (`39ed943`); committed evaluation sample (`a34d975`); splicing script, engineering safeguards A1–A11 and strict deterministic mode (`4708213`, `606a43d`, `13eaeca`); bf16 logits kept (decision H4a), with logit precision measured in the smoke run as a limitation only. Ronin test record: 74 passed, 0 skipped for `4708213` (before the safeguards).
* **Post-run verification (after the full run):** the complete A11 suite (`python -m pytest -q -rs src/tests`) was run on Ronin on the M6 code/results branch: **85 passed, 0 failed, 0 skipped** (2 deprecation/future warnings; 9.02 s). This verifies the code that produced the results after the fact; it is not a pre-run check.
* **Run:** full pre-registered run on Ronin (Tesla T4, bf16 emulated, strict determinism), code commit `13eaeca` with a clean tree; 8,067.5 s; peak GPU memory 8.58 GB. Results committed in `0dbfc80`; figures from `scripts/gemma/04_pile_gemma_scope_figures.py`.
* **Validity gates:** V1–V5 all pass. Hook equals `hidden_states[L+1]` in 1,536/1,536 checks; identity and repeat KL = 0.0 exactly; measured L0 69.5 / 84.8 / 75.1 (our measurement) vs 68 / 82 / 73 (the published release `average_l0` values in the SAE IDs, not measured by us).
* **Results (VALIDATION; 512 documents, 253,632 predictions per layer; 95 % document-bootstrap CIs):**
  * Reconstruction (Q1): EV 0.813 / 0.770 / 0.789 at layers 5 / 12 / 19; cosine 0.932 / 0.913 / 0.922.
  * Behavioural splicing (Q2): ΔCE_SAE 0.071 / 0.115 / 0.177 nats per prediction (original CE 1.938); ΔCE_random 0.029 / 0.039 / 0.080; KL 0.082 / 0.120 / 0.179; top-1 agreement 0.887 / 0.857 / 0.838; loss recovered 0.992 / 0.988 / 0.980 against a mean ablation costing ≈ 9 nats.
  * **H-G1 supported at all three layers**, also under the Bonferroni 98.33 % sensitivity interval. Mean d (doc-mean ΔCE_SAE − doc-mean ΔCE_random): layer 5 0.0409546 [95 %: 0.0356024, 0.0462731; 98.33 %: 0.0345367, 0.0489496]; layer 12 0.0773024 [0.0726970, 0.0822347; 0.0715352, 0.0832376]; layer 19 0.0993482 [0.0938464, 0.1051191; 0.0928295, 0.1061659].
  * Sources (Q3, descriptive; 6 sources with ≥ 20 documents): ΔCE_SAE varies more across sources than EV; the SAE/random ratio exceeds 1 in all six (no per-source test was pre-registered).
* **Interpretation:** SAE-splice reconstruction error produced greater next-token behavioural damage than the norm-matched random-error control at all three pre-registered layers. This experiment does not identify the mechanism responsible. There is no layer ranking (each layer has a different SAE and L0), no representation-preservation or causal-intervention claim, and no GPT-2 vs Gemma superiority claim. The direction of the effect matches the GPT-2 Phase 0 finding (§10) that H-G1 replicates.
* **Limitations:**
  * bf16 logits. The smoke run (8 documents) measured mean KL(fp32 ‖ bf16) 0.00083, mean |CE difference| 0.026, top-1 disagreement 2.3 % and max |logit difference| 0.156. This is a measurement floor; results are not adjusted, its effect on the signed paired means was not measured. The hardened smoke run is retained as the evidence bundle `results/gemma2_pile/gemma_scope_splicing/smoke_hardened/`, committed from Ronin in the M6 evidence-bundle commit (the older `smoke/` folder is not used).
  * One SAE per layer, so CIs are not seed variability.
  * Possible pretraining exposure of Gemma to The Pile.
  * Loaded model and tokenizer commits recorded as `unverifiable` (A6).
  * Natural source mixture; 10 of 16 sources LOW-N.
* **Next:** the Gemma GoT frozen-probe experiment remains a stretch goal only (roadmap M3); a descriptive GPT-2/Gemma side-by-side belongs to X2.
* **Scope of the evidence:** cross-model generalisation evidence for reconstruction and behavioural faithfulness only. Gemma information faithfulness and causal faithfulness were not tested in M6.
* **Related but separate:** R3 (Gemma Scope width × L0 ladder) moved to PR #30 (`dhruv-gemma-r3`) in `2bab391`; COMPLETED, VALIDATION (Tier A), code implemented. Not part of M6.

## 52. Dead-latent audit of the GPT-2 base and R2 SAEs (2026-11-15). Status: COMPLETED (descriptive audit; no model trained or run). Evidence: VALIDATION [VERIFIED]

* **Why:** the instructor asked on 2026-11-10 for the dead-latent fraction of every old (base) and R2 SAE.
  * This is a diagnostic audit, not a new headline result.
  * Gemma Scope is not included, because no document says the request covers it.
* **Method:** stored evaluation artifacts only; no model, SAE or activation was loaded.
  * Script: `results/shared/dead_latent_audit/build_dead_latent_audit.py`.
  * Report: `docs/DEAD_LATENT_AUDIT.md`.
* **Definition (existing, unchanged):** a latent is dead if it never fires (z > 0) on the evaluated corpus.
  * Source: `src/evaluation/faithfulness_metrics.py`, `reconstruct` / `dead_fraction`.
  * Corpus: the layer's OWT validation cache, 12,700 non-BOS tokens.
  * Base and R2 were scored by the same function on the same corpus.
  * The R2 training-time AuxK rule (no firing in the last 5M training tokens) is a different rule and is not used.
* **Coverage:**
  * 108/108 base SAEs;
  * 36/36 trained R2 SAEs;
  * 3 R2 frozen-random-decoder baselines, audited separately and not counted as trained SAEs;
  * public res-jb (3 layers) as a labelled reference only.
  * No run is missing.
* **Checks:** all pass. These cover:
  * alive + dead = width;
  * fraction = dead / width;
  * equality with the stored values;
  * no duplicate IDs or hashes;
  * all combinations present;
  * the old-SAE rows of the R2 ladder equal the base rows;
  * the appendix alive-latent ranges for ReLU, TopK and JumpReLU, after the correction below.
* **Results (descriptive):**
  * **Old SAEs have substantial dead fractions,** especially early-layer JumpReLU and TopK.
    * Per run: ReLU 0.20–5.37 %, TopK 6.7–44.7 %, JumpReLU 4.2–95.7 %.
    * Layer-0 JumpReLU is the worst cell: 88.4 % mean, or 84.7 % over the L0-matched seeds.
  * **Every trained R2 SAE has a dead fraction ≤ 0.36 %.**
  * **The same-width R2 TopK-3072 arm has zero dead latents.** So increased width alone cannot explain the reduction.
  * Data, training duration and recipe changed together, so **no causal attribution to any single factor** is made.
  * **No claim is made that a lower dead fraction implies greater information, behavioural or causal
    faithfulness.**
* **Transcription correction:** the JumpReLU alive-latent range "469–2,947" is corrected to **469–2,941**.
  * Corrected in `research_paper/Latex/sections/12_appendix.tex`, `results/shared/m0_within_layer_reanalysis/README.md`
    and `README.md`.
  * 2,941.0 is the value in M0 `architecture_by_layer.csv`, which is unchanged. This is not a new result.
* **Status:** documented, not committed. It awaits the user's local commit.

## 53. Method A layers 5/6/9 extension audited and excluded from the final scope (2026-11-16). Status: EXCLUDED (documentation only; no experiment run). Evidence: VALIDATION, EXPLORATORY [BRANCH-ONLY]

* **Branch:** `simba-method-a-multilayer` (Simbanegavi Simbarashe). The local ref is at `b64e6ed`; `origin` is at
  `7f2557b`.
* **Commits:**
  * `28ad5cf`: scripts 22/23 for layers 3 and 9.
  * `b64e6ed`: layer 3 replaced by layer 5. Scripts only; these are already in this branch's history.
  * `7f2557b`: results in `results/geometry_of_truth/method_a_multilayer/`, 12 files. Not merged.
* **Design:**
  * Method A (GoT group-A reconstruction with OWT replay) vs an OWT-only control, 500 steps.
  * ReLU / TopK / JumpReLU × seeds 42 / 1042 / 2042.
  * New layers 5 and 9 (36 fine-tunes). Layer 6 reused from `method_a_layer6/per_sae.csv`.
  * Validation only; no test rows.
* **Result:**
  * The success criterion was met in **1/9 cells** (L5 ReLU, paired change −0.066 in the frozen B-MLP gap). The
    criterion: Method A lower than both base and OWT-only on all 3 seeds, with mean > 2 sd.
  * All guards pass in every cell.
  * Method A lowered the gap in 25/27 seed pairs.
* **Unresolved layer-9 disagreement with IMP-L (`multilayer_finetune/`):**
  * IMP-L classes L9 ReLU and L9 JumpReLU as PRELIMINARY IMPROVEMENT; this branch does not.
  * The base B-MLP gaps for the same base SAEs differ (ReLU 0.214 vs 0.246, TopK 0.160 vs 0.198, JumpReLU 0.258 vs
    0.234), so the two evaluation pipelines are not identical. The cause was not investigated.
* **Provenance caveats:**
  * Outputs renamed after the run. `eval_info.json` records the `b64e6ed` evaluation-script hash, whose code writes
    `*_3_6_9` filenames. The committed files are named `*_5_6_9`, and the script was edited in `7f2557b`.
  * The pre-registration was written by the script at run time and committed together with the results.
  * `pretraining_hashes.json` still refers to "layer-3/layer-9".
  * The 36 checkpoints are not in `checkpoint_registry.csv`.
  * There is no re-trained-reader analysis.
* **Final scope decision:** EXCLUDED (D45). Not merged and not cited; the branch is kept unchanged as the record.

## 54. R3: Gemma Scope width × L0 ladder on The Pile (pre-registered 2026-11-13, implemented 2026-11-14; branch `dhruv-gemma-r3`, moved from `simba-gemma-m6-results` on 2026-11-14; Dhruv Rai; numbered §20 on `dhruv-gemma-r3`, renumbered §44 when `main` was merged in on 2026-11-16 and §54 on 2026-11-21 to avoid collisions with #31 and #35). Status: COMPLETED, VALIDATION (Tier A; Tier B not run, Deviation 2)

* **Why:** M6 measured one width-16k SAE per layer. For Gemma, the only lever on reconstruction that needs no
  training is to move along the published width × L0 ladder. R3 measures that trade-off with M6's data, metrics and
  controls. It addresses the main question's "improve reconstruction while preserving behaviour" for Gemma.
  Roadmap R3 (named on `sae-research`); the RepE-LM / K1–K2 part is split off as R3b.
* **Design** (full pre-registration: `results/gemma2_pile/r3_gemma_scope_ladder/README.md` and `preregistration.json`;
  decision D46):
  * Same 512 + 64 Pile documents as M6, read from M6's committed manifest.
  * Gemma-2-2B bf16, `resid_post` at layers 5, 12, 19.
  * 54 pinned Gemma Scope SAEs: Tier A, 36 SAEs (16k/65k at layers 5 and 19; 16k/32k/65k at layer 12); Tier B, 18
    SAEs (131k/262k/524k at layer 12). The 1M width is excluded (memory).
  * Per SAE: reconstruction and splicing (ΔCE, KL, top-1, loss recovered) plus a norm-matched random-error control
    with the same random directions for every SAE of a layer.
  * Questions: Q1–Q3 (descriptive); H1 (higher L0 within a width lowers ΔCE_SAE); H2 (wider at matched L0 ±10 % lowers
    ΔCE_SAE); H3 (H-G1 for every SAE, Holm-corrected); Q0b (T4 bf16 vs fp32 on layer 12, 16k, 64 documents).
  * Gates V0–V10.
* **Amendment 1 (2026-11-13, before any code or run):** the hardware changed from an AWS A10G to Kaggle T4 x2,
  because the AWS free plan has no GPU instances.
  * Q0 (T4 vs A10G) and the A10G rerun of M6 are dropped.
  * Q0b becomes "T4 bf16 vs fp32", with fp32 Gemma split across both T4s.
  * Memory placement: 524k SAEs on GPU 1; 1M excluded.
  * Kaggle run plan K0–K6 (each ≤ 10 h; ≤ 30 GPU-h per week). Tier B runs only after Tier A, and only before the
    2026-11-22 freeze.
  * Per-SAE output folders with `DONE.json` and resume. Gate V9: a resumed run must equal a fresh one within
    relative difference 1e-6; bit-identity is recorded separately.
  * `HF_TOKEN` comes from Kaggle Secrets; gate V10 is a secret scan.
  * Gate V6 compares the ladder with M6's committed rows (EXACTLY / WITHIN MARGIN / FAILED).
* **Clarification 1 (2026-11-13, before any run):** V6's active-latent agreement compares the 128-token-chunked SAE
  with the unchunked SAE on the same activations, because M6 did not save its active-latent sets.
* **Implementation (2026-11-14):**
  * scripts `05_pile_gemma_scope_ladder.py`, `06_r3_precision_comparison.py`, `07_r3_figures.py`;
  * tests `src/tests/test_gemma_r3_ladder.py`;
  * `notebooks/r3_kaggle_runner.ipynb`;
  * M6's `pile_splicing.py`, `summarize()` and figure style are reused unchanged;
  * implementation choices are listed in the README, Section 2.
* **Tests (local Windows CPU, before any run):**
  * R3 tests: **51 passed**. They cover chunked SAE equality, identical random directions across SAEs, L0 bands
    reproducing the README table, the H1/H2/H3 rules, placement and run plan, V9 within 1e-6, and an interrupted
    then resumed toy run being byte-identical to an uninterrupted one.
  * Full suite: 128 passed; the 2 failures and 5 errors were already present before R3 and are environment-specific.
* **Dry runs on fake data (not results):** the aggregate step, Q0b and the figures ran end to end on folders built
  from M6's rows. With M6's rows unchanged, V6 reported M6 REPRODUCED EXACTLY.
* **Literature context:** `results/gemma2_pile/r3_gemma_scope_ladder/literature_comparison.md` compares M6 with
  published Gemma Scope, JumpReLU, SAEBench, TopK and end-to-end SAE numbers. Context only; not evidence for R3.
* **Not run (as of 2026-11-14):** no GPU step had executed. V0, V1, model loading, SAE download and the fp32 split
  are first exercised by run K0.
* **Clarification 2 (2026-11-15, `e2b7b3a`, before any result was read):** the first K0 attempt crashed at the end of
  the fp32 step ("CUDA error: unspecified launch failure"). The fp32 reference became its own step, K0F, with
  `CUDA_LAUNCH_BLOCKING=1`. Run records are now written even when a step stops or crashes. R3 tests: 58 passed.
* **Runs so far (2026-11-16):** K1 (layer 5, Tier A) finished on Kaggle in 7.64 h, against 3.11 h projected. K2
  (layer 19) is running. The outputs are on Kaggle, not in the repository, and no metric has been read.
* **Deviation 1 (2026-11-16):** K3 is split into K3a (layer 12, widths 16k and 32k) and K3b (width 65k), so that
  each run stays under Kaggle's 10 h limit. This uses the existing `--widths` option; no code changed.
* **Deviation 2 (2026-11-16, before any Tier A result was looked at):** Tier B (131k/262k/524k, runs K4–K6) is
  cancelled because of the 2026-11-22 technical freeze and the 30 h weekly Kaggle quota. H1–H3 are tested on
  Tier A only (layers 5/12/19, widths 16k/32k/65k, 36 SAEs). Decision D46; README "Deviations".
* **Runs (2026-11-16):** K2 (layer 19) finished in 8.01 h (`K2_20261116T044900Z`) and K3a (layer 12, 16k and
  32k) in 8.85 h (`K3_20261116T141625Z`); V10 PASS for both. K3b (layer 12, 65k) has started. The outputs are
  still on Kaggle and no metric has been read.
* **Amendment 2 (2026-11-16, before any result was read):** the Kaggle weekly quota is now 45 h (Colab Pro
  linked), so the pre-registered 30 h weekly cap is raised to 45 h. No SAE, metric or gate changes; Tier B stays
  cancelled because of the freeze.
* **Runs completed (2026-11-17):** K3b (layer 12, 65k) in 3.61 h (`K3_20261117T003032Z`) and K0F (fp32 reference)
  in 0.21 h (`K0F_20261117T083512Z`). All six runs (K0, K1, K2, K3a, K3b, K0F) finished with V10 PASS; all 36
  Tier A SAEs have complete outputs.
* **Gates:** V0–V5, V7–V10 PASS; V6 **M6 REPRODUCED WITHIN MARGIN** at layers 5, 12 and 19 (not exactly: largest
  relative difference of the per-document sums 0.021–0.036), so M6 and R3 can be shown side by side.
* **Results (VALIDATION; README Section 2):**
  * **H1** (higher L0 within a width lowers ΔCE_SAE): SUPPORTED in 7/7 Tier A cells; all 29 adjacent pairs have CI
    lower bound > 0 (smallest d 0.0132 [0.0114, 0.0152], layer 5 65k). EV secondary: SUPPORTED in 7/7.
  * **H2** (wider at matched L0 lowers ΔCE_SAE): SUPPORTED in all 4 bands formed from measured L0 (layer 12 at
    L0 ≈ 23, 43, 85; layer 19 at ≈ 41). No band formed at layer 5 or at layer 19 L0 ≈ 23 (measured L0s 10.3 % and
    11.7 % apart). Smallest d 0.0081 [0.0059, 0.0104] (layer 12, 32k → 65k at L0 ≈ 80). The wider SAE always had
    the lower measured L0 (1.9–9.3 %).
  * **H3** (H-G1 per SAE, Holm over 36): HOLDS ACROSS THE LADDER, 36/36, no reversal. Smallest d 0.0053
    [0.0023, 0.0087] (layer 5 65k/211). At M6's three SAEs, d matches M6 to three decimals.
  * **Q0b** (T4 bf16 vs fp32, layer 12 16k/82, 64 documents): headline ΔCE_SAE WITHIN MARGIN, mean error
    0.00267 [0.00218, 0.00319] < 0.005. Top-1 agreement BEYOND MARGIN (0.00886 [0.00712, 0.01077] > 0.005);
    the other secondary metrics WITHIN MARGIN.
  * Q1–Q3 descriptive: EV 0.66–0.91, ΔCE_SAE 0.019–0.374, loss recovered 0.957–0.998 across the 36 SAEs.
* **Limitations:** Tier A only (16k–65k); H2 has four bands, none at layer 5; one SAE per configuration (CIs over
  documents, not seeds); the 512 documents were already read by M6; Q0b covers one cell.
* **Analysis code:** `--aggregate` and script 06 unchanged. Figures: new `scripts/gemma/08_r3_vector_figures.py`
  runs script 07 unchanged and writes SVG instead of PNG (Instructor Review #9); PDF could not be written on the
  Windows machine (fontTools DLL blocked by Application Control).
* **Status:** COMPLETED, VALIDATION (Tier A; Tier B not run, Deviation 2).
* **Next:** Simba reviews the aggregate tables and gate checks on PR #30 before merge.

## 55. Final-week programme: audit, cross-model infrastructure, Gemma task baselines (2026-11-21). Status: Phase 1 COMPLETED (infrastructure, gates, XT-G0); XB, XT-G/DX and TI-1 IN PROGRESS
* **Numbering:** recorded as §51 in PR #36; renumbered §55 on 2026-11-21 to follow the team numbering plan (#35 §43–§50, #31 §51–§53, #30 §54).

* **Audit:** `docs/2026-11-21_final_week_technical_audit.md`, approved by the user. Teammate evidence found:
  * M6 (merged into `main`);
  * R3 (PR #30, open);
  * `dhruv-causal` (unmerged, no PR).

  The `sae-research` docs that said "no Gemma SAEs" were out of date.
* **Shared infrastructure:**
  * `src/models/backends.py`: one hook interface for GPT-2 (TransformerLens) and Gemma (HF).
  * `src/evaluation/pile_splicing.py`: byte-identical copy of M6's module from `main`.
  * `scripts/cross_model/00–03`, `10`.
  * 9 new unit tests.
* **Gates [VERIFIED]:**
  * G-HOOK: the TL residual is the HF residual minus its per-token mean (rel. diff ≤ 3e-7).
  * The Pile sample reproduces M6's hashes (576/576).
  * Identity and repeat controls are exactly 0.
  * Gemma SAE ΔCE agrees with M6's own per-document rows (mean diff 0.0004 nats).
  * Layer-major and document-major runs are bit-identical.
* **XT-G0 [VALIDATION, COMPLETED]** (`results/gemma/xtg_task_baselines/`):
  * Gemma GoT, RepE-LM and OWT activations mirror the GPT-2 caches.
  * K1 passes: 6,072 pairs bit-identical before the slot.
  * K7 persona/neutral KL ratio 5.1 (GPT-2: 1.99), p = 7e-77.
* **Ceiling finding (exploratory smoke, L12):** Gemma's original GoT cities AUROC is 1.000. Cities cannot discriminate
  Gemma SAEs at mid depth, so XT-G amendment A2 adds the companies and common_claim DEV families and a d′ metric for
  both models.
* **TI-1 gates:**
  * L1 is not eligible (original pooled cities AUROC 0.51); L8 and L11 are eligible.
  * R0: the generalised fine-tune equals the frozen TSP recipe bit-for-bit.
* **Operational:**
  * Several runs were interrupted by GPU OOM. XB amendments A1–A3 fix this; they are implementation only.
  * A non-destructive disk guard is in place (free space 16 GB; an EBS increase has been requested by the user).
* **Running:**
  * XB, both models, both corpora;
  * XT-G/DX: Gemma all layers, then the GPT-2 depth-matched layers;
  * TI-1: L11 TopK, L8 BatchTopK, L8 ReLU.
* **Tracker:** `results/cross_model/FINAL_WEEK_TRACKER.md`.

## 56. TI-1: TSP generalisation across layers and SAE types (2026-11-21). Status: COMPLETED (VALIDATION; pre-registered). Verdict: GENERALISES
* **Question:** does the TSP-R cities effect (L8 TopK, −0.0207) hold at other layers and architectures under the identical recipe?
* **Design:** R2 bases L11 TopK, L8 BatchTopK, L8 ReLU (L1 not eligible: no cities signal); arms base / ctrl (reconstruction-only GoT replay) / tsp / rand (random subspace); 3 seeds × 3 cross-fitted folds; readers fitted on fold B, scored on V; hierarchical seed + city-cluster bootstrap; Holm over cells. Pre-registration and gates (R0 bit-identical repro) committed in `b0f3e84`.
* **Primary (refit-logistic gap, tsp − ctrl):** L11 TopK **−0.042** [−0.053, −0.030]; L8 BatchTopK **−0.015** [−0.024, −0.006]; L8 ReLU **−0.026** [−0.032, −0.020]; all p_holm < 1e-3, 3/3 seeds negative; all SUPPORTED (meaningful).
* **Criteria:** cell_supported 3/3; generalises MET; cost guard MET (tsp vs base NMSE +2.5 / +1.6 / +0.3 %, L0 within ±0.2 %).
* **Specificity:** tsp beats the random-subspace arm in every cell (−0.049 / −0.022 / −0.026). The ctrl arm's OWT cost equals tsp's, so the cost is from the GoT replay, not the truth term. MLP readers move the same way but less, and not always significantly.
* **Limitations:** cities only (no fresh-family transfer tested; TI-2); 3 seeds; GPT-2 only (TI-G blocked on disk). Frozen-probe gains are partly circular and not used.
* **Deviations:** OOM batch-size fix in `stage_eval`; a dict-access bug in `stage_analyze` (crashed before writing; re-run once). Neither changes any computation.
* **Artifacts:** `results/geometry_of_truth/tsp_generalisation/` (README, ledgers, eval/, analysis/); 81 fine-tune checkpoints, not committed, listed in `docs/checkpoint_registry.csv`.

## 57. X0: token exposure within the R2 runs (run 2026-11-21; pre-registered 2026-11-13). Status: COMPLETED (VALIDATION, descriptive)
* **Run:** the frozen ladder commands at layers 1/8/11 on 108 mid-run checkpoints (10M/25M/50M; hashes verified first), plus the committed final-checkpoint rows; analysis `scripts/shared/r2_scaling_analysis.py`. No cell outside the L0 band.
* **Result:** 25M → 50M (exposure only, constant LR) IMPROVES on OWT NMSE in 12/12 cells (median −8.8 %) and spliced ΔCE in 11/12 (−12.9 %); 10M → 25M: 12/12 (−17.1 %) and 11/12 (−26.7 %). No cell WORSENS. Pre-registered reading: **R2 had not saturated in exposure at 50M**, with diminishing returns.
* **Secondary:** the SAE/noise ΔCE ratio stops improving after 25M (2/12), i.e. extra exposure shrinks the error rather than making it less harmful per unit norm.
* **Limits:** mid-run checkpoints are not budget-matched runs; not a scaling law; does not attribute old → R2 to data.

## 58. SIL: SAE-in-the-loop mediated persona intervention (run 2026-11-21; pre-registered 2026-11-13). Status: COMPLETED (VALIDATION); specificity INCONCLUSIVE
* **Gate:** PASSED (pilot R2/old TopK s42: spliced persona KL CI low 0.035 / 0.036; ~2 min per triple).
* **Full run:** 19 triples (6 families × 3 seeds + random-decoder control). Every trained family is **MEDIATED** at D0, D1 and D2 on every seed by the pre-registered rule.
* **Validity caveat:** the pre-registered **negative control (random-decoder TopK) is also MEDIATED**. So the rule does not separate trained SAEs from a random-decoder autoencoder, and MEDIATED is not evidence of SAE-specific mediation (D49).
* **Descriptive (discriminating):** effect retained at D2 (SAEs at layers 1, 8, 11): TopK / BatchTopK / JumpReLU 0.82–0.92; both ReLU families ≈ 0.5, the same as the random-decoder control (0.51). The control's neutral-swap effect is 3–10× larger.

## 59. XB: matched cross-model SAE splicing, primary 1024-token arm (2026-11-21). Status: COMPLETED (VALIDATION); decisive context caveat
* **Runs:** Gemma (26 layers, Pile + OWT-XM shared span; own-1024 at triplets) and GPT-2 (12 layers, 159 SAEs, shared span). Frozen analysis v1. Gates: identity / repeat 0.0, V_M6 PASS.
* **Finding that dominates the arm:** the GPT-2 SAEs (trained at 128 tokens) break down on the ~700-token shared span. res-jb EV −0.06 to −3,266 with L0 180–2,616 (vs 15–68 at 128 tokens); R2 EV 0.15–0.72 (vs 0.87–0.98). Gemma Scope (trained at 1024) stays in distribution (EV 0.74–0.88).
* **Pre-registered outcomes as computed:**
  * XB_H1 supported for Gemma 64/64 cells. GPT-2: 0/318 under Holm, but that is **infeasible by design** (bootstrap p floor 0.002 × 159 tests; correction 2026-11-22). 243/318 are supported by their own CI (descriptive); 70 are contradicted (the inflated-error-norm artefact);
  * XB_H2: no matched stratum (0/54 pairs pass the frozen ±15 % rule), so all rows are descriptive;
  * XB_H3: no Gemma depth trend.
* **Reading (D50):** no primary-arm GPT-2 vs Gemma comparison is interpretable as an SAE comparison. The context-controlled comparison is A4 (128 tokens; frozen before this analysis was read).

## 60. PCA-CM-T: TEST confirmation of capacity-matched PCA (2026-11-22). Status: COMPLETED (TEST; rows previously exposed in M5, PCA arms unseen)
* **Protocol:** rules frozen 2026-11-13. The runner reproduced the validation PCA-CM outputs exactly (116/116). The pre-TEST addendum was pushed (`0046569`) before any TEST row was read. One RAM-guard abort happened before any output; it was relaunched unchanged.
* **Results (452 TEST rows):**
  * **P1 CONFIRMED:** 0/20 trained SAEs worse than PCA at k = 128.
  * **P2:** 1/3 confirmed (L11 R2 ReLU).
  * **P3:** 4/8 confirmed (L8 old ReLU, L8 res-jb, L11 R2 ReLU, L11 res-jb).
  * The counts match the validation multiplicity check.
* **Reading (D51):** "no SAE is worse than capacity-matched PCA" is now TEST-confirmed. "SAEs beat capacity-matched PCA" holds only for the confirmed cells.

## 61. XB A4: 128-token shared-span arm (2026-11-22). Status: COMPLETED (VALIDATION, sensitivity); Holm outcomes infeasible by design
* **Design:** frozen and pushed (`0c15597`) before the primary analysis was read. The same documents, SAEs, controls and frozen runner / analysis were used, redirected to `a4_ctx128/`. Gates: identity / repeat exactly 0.
* **Context fixes the GPT-2 breakdown:** res-jb EV 0.95 / 0.86 / 0.81 and L0 15 / 67 / 61 at L1 / L8 / L11, matching its 128-token values; R2 EV 0.81–0.98 for the individual trained SAEs (per-layer means 0.83–0.95, including the frozen-decoder control at 0.57–0.68).
* **Outcomes:**
  * XB_H1 GPT-2: 297/318 supported by CI (Holm 0/318 is infeasible);
  * XB_H1 Gemma: 49/52;
  * matched pairs: 0/54;
  * context change: 269/324 cross-model differences SHRINK by uncorrected CI (loss recovered 54/54, KL 53/54); Holm 0/324 is infeasible.
* **Design flaw disclosed (D52):** with a 1,000-resample bootstrap the p floor is about 0.002, so Holm over 159 or 324 tests cannot reach 0.05. This affects the frozen XB analysis and the A4 comparison alike. The Holm labels carry no evidential weight. No criterion changed. A higher-resolution re-analysis would be post hoc and needs approval.
* **Reading:** at matched context both models' SAEs are more harmful than norm-matched random error (SAE / random ΔCE GPT-2 1.5–4.8, Gemma 0.7–3.0). The primary-arm cross-model gap is largely the GPT-2 context mismatch.

## 62. E1: TopK at task-level matched sparsity (2026-11-22). Status: COMPLETED (VALIDATION). Headline NOT robust
* **Design (pre-registered 2026-11-21; amendment E1-A1 single-threaded probe BLAS, user-approved after the first gate failed at 2.8e-4):** 36 old-recipe TopK SAEs (3,072 latents) at k\* = the task-prompt L0 of ReLU / JumpReLU (23–216; TRAIN prompts), layers 1 / 8 / 11, 3 seeds. M2 / M4 metrics compared with the committed M2 / M4 baselines. Gate after E1-A1: G1 0.0, G2 0.0, G3 1.2e-7.
* **Result:** of the 4 architecture differences significant at OWT-matched k = 128, **1 persists** at task-matched k\* after BH (L11 persona, JumpReLU `preservation_rec`, +0.045); 3 are ATTENUATED. So 25 % < 75 %: **NOT robust**. GoT cities shows no difference at either k. TopK@k\* vs TopK@128: no clear change in 15/18 cells.
* **Reading:** the M2 / M4 architecture differences on task prompts were largely confounded with the up-to-5× task-level L0 mismatch. Old SAEs only; no R2 or cross-model claim.

## 63. XT-G / DX: truth and honesty preservation in both models, with rotation-vs-loss diagnostics (2026-11-22). Status: COMPLETED (VALIDATION)
* **Coverage:** Gemma Scope 16k at 26 layers; GPT-2 res-jb at 11 layers, plus R2 / old at the matched layers (410 SAE × task cells). GPT-2 L0 is not evaluable (statement-independent final-token embedding). Frozen analysis with deviations A4 (CI-derived BH p; conservative z-test).
* **No READOUT_SHIFT in any cell:** frozen-probe drops are not a linear readout shift.
* **Persona information is lost in both models:** INFORMATION_LOSS in Gemma 26/26 and GPT-2 56/56 cells; beyond error-matched PCA in 21/26 and 34/56. The neutral control loses as much in Gemma, so the loss is not honesty-specific.
* **SUPPRESSION** (SAE error concentrated along the task direction: truth for GoT, the persona / neutral label direction for RepE): Gemma 130/130, GPT-2 258/280 cells.
* **GoT cities:** Gemma is mostly at ceiling (20/26); GPT-2 loses information in 35/56, 22 beyond PCA.
* **Cross-model (descriptive):** Gemma Scope keeps relatively more persona information than res-jb at matched depth (headroom-normalised gap 0.33–0.52 vs 0.60–0.85). No ranking claim.

## Recovery and final day (2026-11-23). Status: recovery COMPLETED; TI-2 / TI-4 analyses COMPLETED; TI-3 WITHDRAWN; ladder PARTIAL; XC-3 and XC-2 PRE-REGISTERED, running

Full record: [`2026-11-23_recovery_and_final_day.md`](2026-11-23_recovery_and_final_day.md). This entry is appended on
`sae-research` (user decision, 2026-11-23). The final-week PR stack (`final-week/p2…p16`) is left untouched, so § and
D numbers are deliberately not assigned here.

* **Recovery [VERIFIED]:**
  * The original instance was lost. `sae-project/` and the HF cache were restored from its EBS volume: 120.7 GB,
    0 errors.
  * Checkpoints: 897/897 match the registry SHA-256 on both sides.
  * Lost (instance storage): the TI-2 / TI-4 checkpoints (their hashes are kept in the ledgers) and the 32k/65k
    ladder weights.
* **TI-2 TSP-MF [VALIDATION, COMPLETED]: NO TRANSFER DETECTED.**
  * MF-H1 (companies, tsp_mf − ctrl): +0.0020 [−0.0096, +0.0137], p 0.73.
  * MF-H4 (cities): −0.0254, met.
  * MF-H5 (guard): met.
  * Costs met: NMSE +2.7 %, ΔCE +2.8 %, L0 128.
  * Declared analysis deviation: a wrapper allows pickle for the pipeline's own `eval/orig.npz` only, because the
    frozen analysis crashed on object arrays. No criterion changed.
* **TI-4 TSP × KL [VALIDATION, COMPLETED]: COMBINES** (reviewed against the frozen rules; every verdict reproduces).
  * F-H1 −0.0259 [−0.0362, −0.0156].
  * F-H2 −0.0120 (9/9 pairs).
  * Holm 6.5e-4.
  * F-H3 INCONCLUSIVE.
  * Costs met.
* **TI-3: WITHDRAWN** under its pre-registered schedule rule; never trained, no result.
* **Ladder batch 2: PARTIAL.**
  * Done: XB L12 for 16 SAEs.
  * Missing: the XT-G arm (weights lost) and the batch-2 analysis.
* **XC-3 steering parity: PRE-REGISTERED** (frozen 14:40 UTC before any VALIDATION/TEST scoring), running.
  * One RepE-LM persona protocol for both models.
  * T-B triplet, ≥ 200 controls, plus a reconstruction-direction arm.
* **XC-2 Gemma GoT causal: PRE-REGISTERED** (port of `dhruv-causal` 22), queued.
* **Deferred by the user:** XC-1, XF, M4. NOT RUN.

### XC-3 steering parity: results (2026-11-23). Status: COMPLETED (confirmed test result for H1–H3; H4 descriptive)
* **Setup.** One RepE-LM persona-steering protocol at the final token, run on both models. TEST was run once: 344
  pairs, 86 statements. Every sanity check is exactly 0. About 46 GPU minutes.
* **H1 (the honesty direction beats 200 Gaussian and 200 SAE-feature controls, Holm): met at 5/6 cells.**
  * GPT-2 L3/6/9: E_raw 0.048 / 0.068 / 0.130.
  * Gemma L12/19: 0.147 / 0.091.
  * **Not met at Gemma L5** (0.002).
* **H2 (the SAE-reconstruction direction steers): met at the same 5/6 cells.**
* **H3 (retention E_rec/E_raw ≥ 0.8): INCONCLUSIVE at all 5 cells.**
  * Point estimates: 0.69, 0.34, 0.83 (GPT-2); 0.97, 0.86 (Gemma).
  * Every CI spans 0.8.
* **H4 (descriptive).**
  * Mid depth: Gemma retains more than GPT-2 (R difference +0.63 [+0.14, +1.40]), and its E_raw is higher (+0.079).
  * Late depth: no difference.
* **Reading.** The honesty direction steers specifically in both models at mid and late depth, and the public-SAE
  reconstruction direction keeps a large but imprecisely measured share. Retention preservation is not established.
* **Exposure.** The GPT-2 TEST rows had been read once before (H1-TEST); the Gemma rows were pristine.
* Source: `results/cross_model/xc3_steering_parity/`.

### XC-2 Gemma GoT causal test: results (2026-11-23). Status: COMPLETED (confirmed test result for families A, C1, C2; TEST rows previously exposed, disclosed)
* **Setup.** Port of the `dhruv-causal` GPT-2 protocol to Gemma resid_post 8/12/16/21 with Gemma Scope 16k: 600
  controls, BH within families. TEST run once: 113 pairs, about 61 GPU min. Every path check is exactly 0.
* **Power:** the positive control is detectable at λ = 0.01 at every layer.
* **T1 met for the mass-mean direction at all 4 layers.** +s effect: +0.71 / +1.98 / +2.55 / +3.39 nats, every CI
  low > 0, BH p 0.003, and −s reverses the sign. The frozen logistic-probe direction meets T1 only at L16.
* **T2.**
  * The SAE reconstruction direction is met at all 4 layers (+1.56 to +3.75).
  * Top-10 latents: L8, L12.
  * Top-1 latent: only L8.
* **Reading.**
  * Unlike GPT-2 (null under the same protocol), Gemma's truth direction causally raises the true-country
    preference.
  * The Gemma Scope reconstruction direction keeps the effect; single latents mostly do not.
* **Caveats.**
  * At the selected strengths, random controls lower the margin by about 1.6–1.9 nats, so the absolute CIs are the
    conservative evidence.
  * The L8 strength came from a non-monotonic validation curve.
  * Baseline accuracy is 94 % (ceiling).
  * The cities TEST rows were previously exposed.
* Source: `results/cross_model/xc2_gemma_got_causal/`.

### XF fresh geonames cities TEST (2026-11-23). Status: IN PROGRESS (pre-registered and frozen; DEV gate passed 8/8; TEST not yet read)
* **Build.** A new cities family from geonames: population 200k–500k, disjoint from GoT cities, GoT template and
  country pool. 713 cities: DEV 263, TEST 450. All leakage checks are 0.
* **Plan for the TEST pass, read once:**
  * (P1) public-SAE refit and frozen truth gaps, GPT-2 L3/6/9 and Gemma L5/12/19;
  * (P2) TSP-R and TI-1 tsp − ctrl on never-used cities.
* **Gate.** Every cell clears 0.70 on DEV (GPT-2 0.77–0.81, Gemma 0.95–1.00).
* Source: `results/cross_model/xf_fresh_cities_test/`.

### XC-1 Gemma site sweep and M4-G (2026-11-23). Status: IN PROGRESS (pre-registered and frozen; XC-1 full run started 19:23 UTC; M4-G queued)
* **XC-1:** the M3 protocol on Gemma resid_post, 9 layers × 5 position groups.
* **M4-G:** the M4 decomposition with Gemma Scope 16k at the confirmed XC-1 sites, plus the A1-style mid site.
  H4c is omitted.
* Both were frozen before any Gemma VALIDATION pair was scored. Smoke tests used TRAIN only.

### XF fresh geonames cities TEST: results (2026-11-23). Status: COMPLETED (confirmed test result; pristine TEST, read once)
* **Run.** One pass: 900 TEST statements (450 cities, never used before), 182 hash-verified SAEs, readers fitted on
  fresh DEV, 606 s.
* **P1, public-SAE preservation: LOSS at every informative cell.**
  * Refit gap: GPT-2 L3/6/9 +0.045 / +0.053 / +0.037; Gemma L5 +0.036. All CIs exclude 0.
  * Frozen gap: 0.09–0.13.
  * Gemma L12/L19 are at ceiling (original AUROC 0.998), so uninformative.
* **P2, TSP vs ctrl: FAILS TO REPLICATE (0/4 cells).**
  * TSP-R L8 TopK −0.0007 [−0.0034, +0.0020], NO MEANINGFUL EFFECT.
  * TI-1 L8 BatchTopK and L8 ReLU: NO MEANINGFUL EFFECT.
  * TI-1 L11: INCONCLUSIVE.
* **Secondary.**
  * The GoT-replay control itself narrows the gap vs base (−0.014 L8 TopK, −0.026 L8 ReLU).
  * tsp beats the random subspace at L8 TopK (−0.0048, 8/8 seeds).
* **Reading.**
  * The VALIDATION-level TSP advantage does not generalise to a new city population.
  * On fresh data, the benefit comes from domain replay, not from the truth-subspace term.
  * The public SAEs' truth losses are confirmed at TEST level.
* Source: `results/cross_model/xf_fresh_cities_test/`.

### XC-1 Gemma site sweep: results (2026-11-23). Status: COMPLETED (validation finding; TRAIN selection, VALIDATION confirmation; no SAE; TEST never loaded)
* **Run.** 14,200 fixed-shape forwards, 5,084 s; 400 TRAIN pairs (100 statements), 356 VALIDATION pairs
  (89 statements). Every hard sanity check exactly 0.0; script hash matches the frozen pre-registration.
* **TRAIN.** 24 of 45 cells pass (Holm over 45, above the 200-draw random q95, non-trivial).
* **Selected and confirmed (2/2):**
  * earliest: L0 slot, R_A VALIDATION 0.108 [0.077, 0.144], E_share 0.98;
  * peak + latest: L23 final, R_A VALIDATION 0.108 [0.077, 0.145], E_share 0.98.
* **Stop rule not triggered: M4 on Gemma is justified.** M4-G started 20:48 UTC at L0 slot, L23 final and the
  pre-registered mid site L12 final (E_share 0.51 TRAIN; confirmed on VALIDATION T2–T4 with original activations,
  T_full 0.080 [0.051, 0.115], excess over synonym 0.030 [0.010, 0.054]).
* **Site map.** Persona-token (slot) share falls 0.98 → 0.04 from L0 to L16; final-token share rises 0.24 → 0.98 from
  L8 to L23; post-slot instruction tokens carry 0.46–0.56 at L5–L12. Same two-site structure as GPT-2 M3
  (descriptive only).
* **Limitations.** 9 of 26 layers; 100 of 417 TRAIN statements.
* Source: `results/cross_model/xc1_gemma_site_sweep/`.

### M4-G Gemma SAE patch decomposition: results (2026-11-23). Status: COMPLETED (validation finding; TEST never loaded)
* **Run.** 945 fixed-shape forwards, 392 s; 356 persona and 178 neutral VALIDATION pairs; Gemma Scope 16k canonical
  at L0, L12, L23. Hard sanity checks pass, and T_full equals the XC-1 R_A exactly at all three cells.
* **Preservation T_rec / T_full (T2–T4):** L0 slot 0.959 [0.945, 0.969]; L12 final 0.753 [0.679, 0.807]; L23 final
  0.701 [0.640, 0.755].
* **H4a (sufficiency) and H4b (rec > err) met at 3/3 sites** (BH q ≤ 7.5e-6).
* **Reading.** At the early persona token the reconstruction is behaviourally sufficient (additive reading allowed).
  At the final token (L12, L23) the effect is interaction-dominated (|I|/T_full 0.29–0.33): reconstruction alone
  restores 70–75 %, error alone 5–14 %, so only bounds are interpreted. Same pattern as GPT-2 M4 (93–97 % early slot,
  62–68 % late final; descriptive).
* **Not run:** H4c (feature patches), a declared deviation; no feature-level claim.
* Source: `results/cross_model/m4_gemma_patch_decomposition/`.

## 64. Gzipped per-document outputs: verification, D55 heading and preflight (2026-11-26). Status: COMPLETED (infrastructure; no experiment run)
* **Why:** CI failed on `main` and on PR #41 because two XB GPT-2 `per_doc.csv` files (27.2 MB) exceed the 25 MB
  repository-hygiene limit. PR #53 stores them gzipped. Review found that the frozen loader
  (`03_matched_splicing_analysis.py:load_runs`, reused by `07_a4_context_comparison.py`) **skips** a run folder
  without `per_doc.csv`, so re-running from a fresh checkout would drop the GPT-2 runs without an error.
* **Verification (evidence label: validation of storage, not of any result):** for #53's 2 files and #41's 2 A4 files,
  `gzip -t` passes, the decompressed bytes are identical (`cmp`) to the uncompressed originals in Git history
  (`main` for #53; `15e78e7` for A4), SHA-256 equals the committed sidecar, the gzip header has mtime 0 and no name,
  and `gzip -n -9` reproduces the committed `.gz` exactly.
* **Change:** D55 heading for the 2026-11-23 note (text unchanged); `scripts/shared/compressed_outputs_preflight.py`
  (`--verify` read-only; default requires decompressed files with matching hash; `--decompress` never overwrites;
  `-- CMD` runs the analysis only after a pass); 11 tests, including the hazard on the unmodified frozen loader and an
  integrity check of every committed `.gz` (runs in CI through the unit tests); decompressed paths git-ignored.
* **End-to-end check:** through the preflight (`--decompress`, then default mode `-- 03 --tag zz_full_check`, CI-pinned
  environment, scratch worktree; locally held `sum_x.npz` symlinked after matching `runs_sum_x_sha256.txt`), the
  **unmodified** frozen `03` reproduces the committed `analysis_v1/`: same 382 SAE rows and 54 cross-model rows,
  identical columns, every verdict / label and gate identical (V_M6 within tolerance at layers 5 / 12 / 19), numeric
  differences ≤ 1.4e-12 relative (summation noise). Without `sum_x.npz` (not committed, README §3) `03` stops at the
  V_M6 gate because EV is undefined; that is pre-existing and unrelated to the gzip storage. Scratch outputs deleted.
* **Not changed:** frozen scripts, criteria, thresholds, results, the hygiene limit, the CI workflow.
* **Validation:** full CI step list run under the CI-pinned dependency set (torch 2.14.1+cpu, numpy 2.5.3,
  pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0, transformer-lens 3.9.0, pytest 8.4.2; Python 3.14.4
  locally vs 3.14.10 on CI).

## 65. C4 integrated: GPT-2 GoT causal truth-direction test, selective extraction from `dhruv-causal` (2026-11-26). Status: COMPLETED (integration; no experiment run)
* **Work by Dhruv Rai** (pre-registered and run 2026-11-10 on Kaggle; PR #26 closed unmerged). Integrated under D56.
* **Result (TEST, single pass, 113 cities pairs, 600 controls per layer):** the unembedding positive control is
  detectable at a 1 % dose at layers 4/6/8/10 (p = 1/601); mass-mean and logistic-probe truth directions are not
  distinguishable from random directions (best one-sided p 0.188; BH ≥ 0.932); 0/108 SAE-direction tests survive BH.
* **Verification:** pre-registration hashes (script, data, splits) match; BH recomputed in all three families; TEST
  exposure and rebuilt-checkpoint provenance recorded in the README §5.
* **Reading:** within the test's sensitivity, the truth directions probes read from GPT-2 do not causally drive its
  answers on cities. Under the same protocol Gemma's mass-mean direction does (XC-2), a descriptive contrast.

## 66. Integration audit of PRs #41–#53, #46 and C4 (2026-11-26). Status: integration line PREPARED locally (not pushed, not merged)
* **Order:** #53, #41, #42, #43, #47, #48, #49, #50 (includes the XC-1/M4-G pre-registration commit) + XF Option B,
  #51, #52, manifest-helper fix, C4 (D56), status corrections (D57); #46 is a separate PR. Every merge conflict was an end-of-file append in the doc
  ledgers except one registry hunk (stale base rows updated on one side only); entries kept in number/date order.
* **Verified per item:** pre-registration and frozen hashes against the committed scripts and inputs; headline
  statistics recomputed from committed result files (E1 BH; XT-G rule counts; XC-3 E values from per-pair KL; XC-2 and
  C4 BH per family; XF labels from the frozen `h1_label` rule and Holm; XC-1 selection/confirmation; M4-G
  preservation and the decomposition identity); TEST exposure; checkpoint provenance; CI-pinned CI at every step.
* **Found and recorded:** E1's BLAS diagnostic was edited after its hash was frozen (the E1 analysis script itself
  matches); XT-G froze script 10 three times across amendments (the final hash matches); TI-2/TI-4 checkpoints lost
  (D57); C4 ran on rebuilt SAEs (0/36 byte-identical, metric-equivalent); XF's geonames statements file (now ids + a
  deterministic, hash-checked rebuild, D57); `append_experiment` had erased `n/a` cells in two historical manifest rows (fixed, restored).
* **Not changed:** no experiment run; no result, frozen script or criterion edited; no branch created; nothing pushed.


## 67. Manuscript recovery and figure reproducibility (2026-11-28). Status: COMPLETED (documentation and code; no experiment run)
The 45-page manuscript compiled on 2026-11-28 had no committed source. It was rebuilt on `paper/manuscript-recovery`
from its recovered PDF (identical 26,318-word text, equations, 13 exact vector figures, all tables, 43 references;
clean build without undefined references; tests 296 passed). The figure script named in Appendix J was lost and has
been recreated as `scripts/shared/build_final_paper_figures.py`: it rebuilds all 13 figures from committed results;
seven are pixel-identical to the originals, the four re-implemented ones (Figs. 1, 2, 6, 8) show the same data with a
redrawn layout. Evidence label: not applicable (no new result). Details: `research_paper/RECOVERY_LEDGER.md`.
Next: Neural Networks restructuring of the manuscript (approved 2026-11-28).

## 68. Neural Networks restructuring (2026-11-28). Status: IN PROGRESS (stopped at the user's request)
Done and pushed on `paper/manuscript-recovery`: the recovered manuscript, recreated figure script, formatting fixes
("Appendix Appendix", bibliography capitalisation), `docs/REVIEW10_AUDIT.md`, `research_paper/AUTHOR_CHECKLIST.md`,
`research_paper/HIGHLIGHTS_DRAFT.md`. Unfinished: `build_final_paper_figures.py --set journal` (simplified Fig. 1,
2 x 2 Figs. 6 and 8, larger Fig. 2 type, "re-fitted" in figure legends, no embedded Gemma titles) is written and ran
once in a scratch folder (exit 0) but its output has **not been visually checked or committed**; the manuscript text
has not been restructured yet. Next steps: (1) run `python scripts/shared/build_final_paper_figures.py --set journal`
and check every figure; (2) point `main.tex` at `research_paper/Latex_Fig_journal/`; (3) move Tables 3, 4, 6, 7 to the
appendices; (4) use "re-fitted" throughout the prose; (5) rebuild, re-run the word/number checks against the recovered
PDF (commit `017763f`), clean build and tests; (6) quality audit and remaining-submission checklist. Pending author
decisions: title, highlights, declarations (see `research_paper/AUTHOR_CHECKLIST.md`). Abstract (248 words) and
highlight limits are unverified against the current Elsevier guide (HTTP 403).

## 69. Neural Networks restructuring, continued (2026-11-29). Status: IN PROGRESS (awaiting the user's review; not committed)
Continues §68 on `paper/manuscript-recovery`. No experiment was run and no result changed. Evidence label: not
applicable (no new result).
* Journal figures generated (`research_paper/Latex_Fig_journal/`, see its README) and checked one by one. Fixed: Fig. 2
  overflowed at the 1.2 type scale and is not redrawn (the recovered original is used); the Gemma figures printed at
  3-4 pt and are redrawn for print (see the final-pass note below); the Fig. 5 legend covered two curves; the
  Fig. 1 "Input tokens" label overflowed its box. Data, axes and marks unchanged.
* `main.tex` points at the journal set. Tables 3 (reconstruction), 4 (Gemma H-G1), 6 (scaling test) and 7 (RepE-LM
  test) moved to Appendices E, H and F. Section 5 tightened to the four findings: cross-model splicing details,
  Method A, feature-patch, SAE-in-the-loop, architecture-at-matched-L0, cross-model information, truth-subspace and
  Gemma width/sparsity details moved verbatim to Appendices C, D, F and H. "re-trained" -> "re-fitted" for the reader
  (manuscript and generated tables).
* Build: clean `latexmk` in an empty directory, exit 0, 46 pages, 0 errors, 0 undefined references or citations,
  0 missing files, 0 overfull boxes, 43 references. Main article (body, declarations, references) pp. 1-26 (was 1-27),
  appendices pp. 27-46. Every number in the f9fd2bc LaTeX source is still in the source.
* Tests (`pytest src/tests`, Python 3.13 with the pinned TransformerLens 3.9.0): 292 passed, 3 skipped, 3 failed in
  `test_compressed_outputs_preflight.py`, all Windows path-separator failures (two also fail on an untouched f9fd2bc
  export); unrelated to the manuscript.
* Next: user review of the PDF; then commit. Open: author items in
  `research_paper/AUTHOR_CHECKLIST.md`; Elsevier limits (abstract length) unverified.
* Final publication pass (2026-11-29): the two Gemma figures (Figs. 4, H.12) redrawn for print at text width with no
  text below 7 pt, from the same hash-checked inputs (every printed value label identical to the recovered figures).
  Appendix copies of moved text trimmed so no sentence appears twice. Clean build: 47 pages (main article pp. 1-26,
  appendices pp. 27-47), 0 errors, 0 undefined references or citations, 0 missing files, 0 overfull boxes, 43 of 43
  references. No number in the f9fd2bc source is missing.

## 70. Manuscript publication-quality cleanup (2026-11-29). Status: DONE locally, awaiting the user's review (not committed)
Follow-up to commit `189e981` on `paper/manuscript-recovery`; layout and wording only, no experiment run and no number
changed. Evidence label: not applicable.
* Figures (journal set): Fig. 2 schematic redrawn at text width (labels inside their boxes); Figs. 3, 5 and 7 redrawn at
  text width with (a)/(b) labels, Fig. 5 legend moved below the panels, Fig. 7 now one figure. Plotted arrays identical to
  the original figure functions (lines, heatmap, bar heights, error bars compared programmatically).
* Text: "Behavioural" in the title and "tokenised" (British spelling throughout); generative-AI declaration no longer
  claims commit metadata names the tool as a co-author (still an author-confirmation placeholder).
* Tables: Tables 1 and 2 ragged-right wrapped columns; Table J.32 a full-size longtable; Tables F.17-F.18 on a landscape
  page; appendix column gap 4 pt. Smallest table text now about 6.4 pt (was about 3-5 pt).
* Bibliography: ragged right, URL breaks at / . - _ only, no space before a full stop after arXiv identifiers.
* Appendix floats: relaxed float rules and a float barrier before each appendix; every appendix's tables and figures now
  appear before the next appendix starts.
* Build: 49 pages (main article pp. 1-26, appendices pp. 27-49), 0 errors, 0 undefined references or citations, 0 missing
  figures, 0 overfull boxes, 43 of 43 references. Numbers: none removed from the source or the PDF text.

## 71. Manuscript author information and declarations (2026-11-30). Status: DONE (instructor review copy)
No experiment run, no scientific content changed. Author e-mails and corresponding author (Aditi Shukla) added; the
declarations (provisional CRediT, competing interests, funding, data and checkpoint availability, acknowledgements,
generative-AI use) filled from the information the authors supplied; no red placeholder remains. Outstanding approvals
and submission steps are in `research_paper/AUTHOR_CHECKLIST.md`. Build: 49 pages (main article 26), 0 errors,
0 undefined references or citations, 0 missing figures, 0 overfull boxes, 43/43 references; body text unchanged apart
from the corresponding-author footnote and the declarations.

## 72. Final capstone report: comprehensive research record (2026-12-01). Status: DRAFT COMPLETE — committed as efd131a, pushed to report/final-capstone-report, and submitted for independent team review in PR #65. Awaiting peer review, CI validation and merge into main.
Deliverable F1 (DATS 6501 final report, due 2026-12-05), separate from the journal manuscript. No experiment was run and
no result file, script, dataset, checkpoint or manuscript file was changed. Evidence label: not applicable (no new
result); the report labels every result it reports.
* **Sources:** the instructor-recommended 39-page manuscript LaTeX at `66af595` (its PDF is stale relative to its own
  source and was not used for numbers), the current manuscript at `ff83215`, committed result files, and this journal.
  Requirements: Instructor Review #11 (2026-11-29), Professor Jafari's manuscript review e-mail (2026-12-01) and Dhruv
  Rai's manuscript review.
* **Output:** `reports/Latex_report/main.pdf`, 103 pages after the presentation cleanup (111 in the first draft), 20 sections and 9 appendices; covers every experiment including
  provenance-only ones (TI-2, TI-4, TI-3, ladder batch 2, branch-only Method A 5/6/9, the historical RepE line) and the
  journal-excluded ones (XC-1, XC-2, XC-3, M4-G, C4, KL ablation, P1, Gemma L11 steering).
* **Corrections relative to the manuscript (all verified against committed files):** R5 caption L1 range 0.93--0.97
  (was 0.94--0.97); bootstrap minimum p 0.001 (was "about 0.002"; `03_matched_splicing_analysis.py` line 140); historical
  0.89 -> 0.05 pooling example replaced by valid GoT and OWT examples (Dhruv's review); "necessary but not sufficient"
  replaced by "not sufficient at achievable quality; necessity not established"; "aligned with the truth label" qualified
  as input-specific alignment (S5 shuffles break input alignment); 31--74 % / 35--79 % attributed to C1--C3; R4 layer-8
  improvement 17.4 % vs control (K1) and 17.0 % vs base (K4) (the suggested 17.7 % comes from rounded values; flagged for
  confirmation); error-term AUROC 0.61--0.68 (was 0.62--0.68); S5 frozen-gap ranges 0.26--0.31 and 0.20--0.26 from
  `s5_noise_references/by_layer.csv` (README and manuscript: 0.26--0.32 and 0.21--0.26); R2 schedule "linear decay over the
  last 20 %" per the R2 README (manuscript: "cosine decay"). Instructor items also addressed: 101,600-token base SAEs still
  improving; ~1,000x data change in scaling; isotropic-only behavioural reference; no re-fit-under-noise reference; 99.8 %
  architecture share of within-layer NMSE variance; depth x token-position confound; 0.02--0.04-nat effects; Gemma
  context-length dependence (one Pile layer reverses at 128 tokens); Gemma information persona-only (truth ceiling 20/26);
  SIL INCONCLUSIVE; non-significance never read as equivalence; checkpoint archival outstanding.
* **Verification:** `reports/Latex_report/scripts/check_report_numbers.py`: 334/334 ledger rows pass (238 recomputed from
  result files, 96 traced to committed documents); `number_coverage.py` lists the remaining prose numbers (mostly sample
  sizes, constants and repeats) for manual review. `verify_citations.py` plus manual checks: 44/44 entries verified (arXiv,
  Crossref, PMLR, NeurIPS proceedings, OpenReview, live URLs). Clean `latexmk` build: 0 errors, 0 undefined references or
  citations; one 1.7 pt overfull line inside a caption copied unchanged from the manuscript.
* **Next steps:** (1) independent team review of PR #65 (Dhruv Rai's review procedure: rebuild, re-run
  `check_report_numbers.py` and `verify_citations.py`, spot-check ledger rows and prose numbers); (2) each team member
  confirms or edits their contribution paragraph (report Section 19); (3) CI validation of PR #65; (4) confirm the R4
  percentage wording (17.4 % / 17.0 % committed vs 17.7 % suggested) with the instructor; (5) merge PR #65 into `main`
  after approval; (6) submit the report by the 2026-12-05 deadline.
* **Presentation and wording cleanup (2026-12-01, after the user's review of the 111-page draft):** short List-of-Figures
  and List-of-Tables captions (full captions kept in the body; copied tables' headers record the addition); nearly empty
  pages removed (reading guide on one page; Gemma appendix figures placed with their text); the 9-column RLM-RP
  fine-tuning table split column-wise into two portrait tables with identical rows (`tables/ms/t_rlm_finetune_split.tex`)
  and the IMP-L sparsity table given its own landscape page; caption overflow and TOC subsection-number spacing fixed;
  title page reads "Submission deadline"; the abstract states that pre-registration applies from 8 November and not to
  earlier pipeline, exploratory and pilot experiments; Section 16 now lists all held-out evidence (base reconstruction,
  M5 incl. R4, H1-TEST, PCA-CM-T, XF, C4, XC-2, XC-3) instead of implying that everything else is validation, labels the
  structured-error row as validation with a descriptive test measurement, and adds principal-findings rows for XF (P1, P2)
  and XC-3. No value, classification, figure or table removed; the 17.4 % vs 17.7 % item remains open for the instructor.
  Rebuilt: 103 pages, 0 errors, 0 warnings, 0 overfull boxes; ledger 334/334; citations 44/44.

## 73. Journal manuscript revision for Professor Jafari's review (2026-12-01). Status: DONE locally, awaiting author review (not committed, not pushed, not submitted)
Numbered 73 because §72 (final capstone report) exists on `report/final-capstone-report` (PR #65), which is not merged
here. Branch `paper/instructor-final-revisions` at `ff83215`. This is a manuscript revision, not part of the experimental
programme: no model was trained or run, no result, pre-registration, dataset or checkpoint was changed, and the
capstone report was not touched. Evidence label: not applicable, except the post hoc analysis below (EXPLORATORY).
* **Review:** Professor Amir Hossein Jafari's manuscript review e-mail and working session of 2026-12-01 (items A–L,
  language, co-authorship). Every item is answered in `research_paper/submission/PROFESSOR_FEEDBACK_RESPONSE_MATRIX.md`.
* **Scientific revisions (all values re-verified from committed files):** base SAEs' ~100k-token, non-converged training
  stated; scaling = ~984× unique tokens + 4× width + new recipe (31–74 % / 35–79 % attributed to C1–C3; equal-width A1
  reported); isotropic-only behavioural reference and missing variance-matched enrichment control stated; S5 alignment
  called input-specific; reader-specific information conclusions, no re-fit-under-noise reference; within-layer truth
  link "not identifiable" (99.8 % architecture share); depth × token-position confound and 0.02–0.04-nat effect size;
  "necessary but not sufficient" replaced by "not sufficient at the achieved quality; necessity not tested"; rank-4
  result qualified to layer 8; pre-registration scope corrected; Gemma claims qualified by context (A4: Pile layers 0–2
  fail at 128 tokens) and population; PCA evidence separated by constraint and evidence level, no equivalence claim.
* **Numerical corrections:** bootstrap p floor 0.001 (not ~0.002); Holm floor applies to GPT-2 families only (Gemma
  64/64 valid); R4 17.4 % / 16.3 % vs control and 17.0 % / 16.1 % vs base (17.7 % comes from rounded values; instructor
  to confirm); Table D.5 caption 0.93–0.97 (also in `scripts/shared/build_paper_artifacts.py`); historical 0.89 → 0.05
  example replaced by GoT 0.56 → 0.27; error-term AUROC 0.61–0.68; S5 0.26–0.31 and 0.20–0.26; R2 schedule linear decay
  over the last 20 %; S5 92/99 includes scaled SAEs; PMLR pages for `paulo2024automatic`.
* **New table:** one-page finding-to-evidence Table 2 (`tables/t_findings.tex`); the final-phase table moved to App. J.
* **Post hoc sensitivity (EXPLORATORY, not pre-registered):** `results/cross_model/posthoc_xb_highres_bootstrap/` with
  `scripts/cross_model/26_posthoc_xb_highres_bootstrap.py`: XB_H1 re-analysed with 200,000 document resamples (seed
  20261201); gate reproduced all 752 frozen p-values and intervals (after a tolerance fix for CSV float round-trip,
  documented before any result was read). No uncorrected verdict changed; at 128 tokens Holm supports 287/318 GPT-2
  cells (0/318 at 1,000 resamples), Gemma unchanged (26/26, 23/26); 1,024-token GPT-2 arm (excluded) has 69
  Holm-contradicted cells. Pre-registered XB/A4 classifications unchanged.
* **Authorship (provisional):** Professor Jafari added as second author (GW Data Science Program, Columbian College of
  Arts and Sciences; official faculty page read 2026-12-01); CRediT Methodology, Validation, Supervision, Writing –
  review & editing; Conceptualization not substantiated, flagged (`research_paper/submission/JAFARI_CONTRIBUTION_AUDIT.md`).
  Instructor-only acknowledgement removed. Student roles unchanged.
* **Language:** abstract (250 words), introduction, results, discussion, limitations and conclusion rewritten for
  direct, British-English academic prose; technical meaning and numbers preserved.
* **Verification:** `research_paper/verification/` claims ledger 79/79 PASS (72 recomputed, 7 traced); clean build 53
  pages (main article 29, was 26), 0 errors, 0 overfull, 0 undefined references/citations; 11 of 53 pages inspected.
* **Journal preparation:** the Neural Networks Guide for Authors could not be read (HTTP 403); requirements recorded as
  unverified in `research_paper/submission/JOURNAL_READINESS_CHECKLIST.md`; cover letter, highlights, file inventory
  and checkpoint archival plan drafted in `research_paper/submission/`.
* **Next steps:** (1) review by Professor Jafari, Aditi Shukla and Dhruv Rai (2026-12-02); (2) all four authors approve
  authorship, CRediT and declarations; (3) instructor confirms the R4 figure; (4) verify the Guide for Authors in a
  browser; (5) decide on checkpoint archival; (6) user commits and merges; (7) corresponding author submits and keeps the
  confirmation for the 2026-12-08 deliverable.

## 74. Manuscript closeout: R4 percentage and checkpoint-archive preparation (2026-12-01). Status: DONE locally (not committed, nothing uploaded)
Continuation of §73 on `paper/instructor-final-revisions` (`ff83215`). No experiment, training, inference, upload or
cloud operation. Evidence label: not applicable.
* **R4 (Task A): NUMERICALLY RESOLVED — INSTRUCTOR CONFIRMATION PENDING.** Per-seed test values
  (`results/shared/m5_confirmatory_test/m5_rows.csv`) give 17.41 % vs the MSE-only control (aggregate means and mean of
  per-seed percentages), 17.04 % vs the scaled base; the suggested 17.7 % equals (0.062 − 0.051)/0.062 from the rounded
  values the manuscript printed (two single seeds are also near 17.7 %); validation pass 17.9 %. The R4 README names K1
  (vs control) as the primary behavioural comparison. 17.4 % kept; §5.4 now prints 0.0623 → 0.0514 and 0.0964 → 0.0807
  and states that percentages use unrounded means. `research_paper/submission/R4_RESOLUTION.md` holds the table and a
  draft reply.
* **Checkpoint archive (Task B): INVENTORY COMPLETED; ARCHIVE PACKAGE PREPARED (documents); AWAITING TEAM ACCESS AND
  AUTHOR APPROVAL.** `research_paper/archive/`: 897 registry rows (897 paths, 896 unique hashes; one byte-identical R1
  repro check) + 50 lost TI-2/TI-4 checkpoints; tiers 1–3 (365 / 354 / 228 files; 16.36 / 16.83 / 6.03 GB measured
  registry sizes) and Tier 4 third-party SAEs pinned by revision. No checkpoint file exists on the 2026-12-01
  workstation and it has no AWS CLI or credentials; the last verification is the 2026-11-23 recovery check (897/897 on
  EBS). Zenodo (limits read 2026-12-01: 100 files, 50 GB per record by default) recommended with per-family uncompressed
  tar packages for Tiers 1–2 (19 files, ~33.2 GB) and an optional Hugging Face mirror; reproduction guide, model cards,
  environment, licensing audit, missing-checkpoint list, CITATION.cff, metadata, upload checklist, current and
  post-publication data statements, and a guarded `zenodo_upload.py` (dry run by default; publish needs `--publish`,
  `--confirm-publish` and a typed confirmation). Not executed.
* **Proofreading:** "Karvonen (2025) shows"; repeated "reconstruction quality" removed from the conclusion; Figures 6 and
  8 placed `[!t]` (no lone-figure pages 18 and 21); Table J.32 moved to the end of Appendix H; "matched-norm" →
  "norm-matched" in hand-written text. Author names, order and affiliations re-checked on the title page.
* **Verification:** claims ledger 83/83 PASS; clean build 54 pages (text to p. 26), 0 errors, 0 warnings, 0 overfull.
* **Next steps:** (1) Aditi runs the read-only access check in `research_paper/archive/ARCHIVAL_STATUS.md`; (2) Dhruv
  reports the Kaggle rebuild location; (3) all four authors approve release, licence and creators; (4) package, sandbox
  rehearsal, draft deposit, author sign-off, publish, download-verify; (5) insert the post-publication data statement
  with the verified DOI; (6) Professor Jafari confirms the R4 explanation.

## 75. Manuscript: checkpoint availability updated from the PR #67 release handover (2026-12-04). Status: DONE locally (not committed)
No experiment, upload or merge. Source: Aditi Shukla's PR #67 (branch `checkpoint-release-instructions`, `3c3c6e8`,
`docs/checkpoint_release/`), read with `git fetch`/`git show` only.
* **Reported by Aditi:** all 897 registered checkpoints match their registered SHA-256; 21 archives dry-run packed and
  re-hashed; the 11 privately staged OpenWebText archives re-downloaded and verified (512/512 checkpoints, 11/11
  archives); 512 OpenWebText-only checkpoints cleared by the team's licensing review; 357 Geometry of Truth checkpoints
  withheld (the dataset repository has no licence; permission requested from Dr. Samuel Marks); 28 RepE checkpoints
  withheld pending author agreement (upstream MIT); no Zenodo record published.
* **Checked here (committed files only; no checkpoint bytes accessible):** the PR's registry equals this branch's; its
  `SHA256SUMS_checkpoints.txt` matches the registry for all 897 paths (0 mismatches); `ARCHIVE_CONTENTS.csv`: 512 / 357 /
  28 in 11 / 9 / 1 archives, 19.59 / 19.10 / 0.53 GB (total 897, 21, 39.22 GB); `MANIFEST_shared.csv` 512 rows, all
  OpenWebText-only. The withheld Geometry of Truth set contains the Method A / IMP-L (81) and TSP-R (120) checkpoints
  behind Finding 4.
* **Manuscript:** Data and code availability rewritten (897 verified; 512 prepared for Zenodo, publication pending; 385
  withheld with reasons; withheld checkpoints include those behind the truth-focused and truth-subspace results); §7
  points to it. No DOI. Build: 53 pages, 0 errors, 0 warnings, 0 overfull, 0 undefined; claims ledger 83/83.
* **Records:** `research_paper/archive/ARCHIVAL_STATUS.md` rewritten around the PR #67 plan; the 2026-12-01 719-checkpoint
  plan, `zenodo_upload.py` and `UPLOAD_CHECKLIST.md` marked superseded (kept); response matrix item L, author checklist
  items 10 and 13, readiness checklist updated.
* **Next:** merge PR #67 after review; agree Zenodo metadata (PR #67 suggests MIT and a different title from
  `research_paper/archive/CITATION.cff`); publish; insert the post-publication statement with the verified DOI.

## 76. Neural Networks journal-compliance revision (2026-12-05). Status: DONE locally on branch `paper/neural-networks-submission-prep` (not committed, not pushed, not submitted)
Branch created from `90598de`; `paper/instructor-final-revisions` still points to `90598de` (the version sent to
Professor Jafari). No experiment, training, inference or result change. Evidence label: not applicable.
* **Abstract** 250 → 238 words (source; 243 in the PDF text), wording only; keywords unchanged.
* **Cross-references:** 14 uncited tables and 3 uncited figures now cited (33/33 tables, 12/12 figures); appendix figure,
  table and equation counters restart in each appendix (Table F.1, Fig. F.1, …).
* **References:** APA 7 via biblatex-apa (biber; elsarticle `nonatbib`). All entries checked on 2026-12-05 against
  arXiv, Crossref, ACL Anthology, PMLR, NeurIPS proceedings and OpenReview; 15 preprints replaced by their verified
  published versions; DOIs, URLs and access dates added; OpenWebText and PyTorch cited; Neuronpedia (unused) removed;
  45 entries, all cited. Outstanding: Engels TMLR year; Vig arXiv vs NeurIPS 2020 version
  (`research_paper/submission/REFERENCE_VERIFICATION_REPORT.md`).
* **Figures:** `build_final_paper_figures.py --publication` (new option; default output unchanged and reproduced
  pixel-identically) writes `research_paper/Latex_Fig_journal_nn/`: TrueType fonts, vector Figure 7 heatmap and colour
  bars; same data and values. Final PDF: 0 Type 3 fonts, 0 rasters (`FIGURE_PROVENANCE_REPORT.md`).
* **Declarations:** data statement names `docs/checkpoint_release/`; AI declaration states that figures were drawn by
  plotting code and no generative AI tool created or altered images or data. Checkpoint status unchanged (897 / 512 / 357
  / 28; Zenodo DOI pending).
* **Submission documents:** `research_paper/submission/` (highlights.docx, cover letter, Editorial Manager metadata,
  compliance matrix, submission checklist, file inventory, data statement, reference and figure reports) and the author
  checklist. Draft package outside the repository: `C:\Users\SIMBAH\Desktop\Capstone\Neural_Networks_Submission_Draft`
  (marked DRAFT — NOT APPROVED FOR SUBMISSION); its source ZIP compiles stand-alone with biber and from the shipped .bbl.
* **Verification:** 54 pages; 0 errors, 0 warnings, 0 undefined references or citations, 0 overfull; claims ledger 83/83.
* **Next:** author approvals; Elsevier declarations-tool document; corresponding author's postal address and phone;
  institutional-compute confirmation; reference decisions; Editorial Manager biber support check; Zenodo DOI.

## 77. Final Neural Networks handover package (2026-12-05). Status: DONE locally (manuscript change uncommitted; nothing submitted)
* Team confirmations: all authors used ChatGPT (OpenAI) and Claude (Anthropic); Professor Jafari agreed to authorship;
  no competing interests; Aditi Shukla corresponding author; funding statement unchanged; section Mathematical and
  Computational Analysis; submission planned 2026-12-07.
* Manuscript: consolidated generative-AI declaration covering both tools and human responsibility
  (`sections/09_declarations.tex`); nothing else changed. Rebuild: 54 pages, 0 errors, 0 undefined; claims ledger 83/83.
* Handover: `C:\Users\SIMBAH\Desktop\Neural_Networks_Final_Submission` and its ZIP (title page, cover letter dated
  2026-12-07, highlights, figures, LaTeX source ZIP, declarations, metadata, guide, checksums). Outstanding: Zenodo DOI;
  final agreement of the manuscript version by the authors before submission.

## 78. Professor Jafari's final textual corrections (2026-12-05). Status: DONE locally (uncommitted; nothing submitted)
Professor Jafari authorised submission once seven textual corrections were made; no new experiment. Applied on
`paper/neural-networks-submission-prep`: PCA pattern stated exactly (SAE significantly worse in 52/81, 59/99, 81/90 cells
under error matching, better in none, rest indistinguishable); identical-token controls stated per objective and the
JumpReLU-to-BatchTopK architecture change noted; truth-decodability null labelled underpowered; necessity argument removed
and rank-4 interpretation made descriptive; "information is lost" replaced by reader-decodability wording throughout;
targeted-objective claims toned down; behaviour and truth regressions explained with the same architecture limitation
(behaviour beta 0.20, p 0.0002 without architecture effects). Abstract 238 words; highlights 1, 3, 5 revised; claims
ledger 93/93 (10 rows added). Conceptualization reviewed (recommendation only). Response matrix:
`research_paper/submission/JAFARI_FINAL_CORRECTIONS_MATRIX.md`. Handover folder and ZIP rebuilt.

## 79. CRediT Conceptualization attribution (2026-12-05). Status: DONE locally (uncommitted)
Conceptualization added to Aditi Shukla, Dhruv Rai and Simbarashe Simbanegavi, as recommended from the documented record
(team-reviewed final report §19: research question and four-property framework shared; proposal and D23 reframing);
Professor Jafari's roles, all other roles, author order and corresponding author unchanged; subject to final team
agreement (`research_paper/submission/CONCEPTUALIZATION_RECOMMENDATION.md`). Manuscript rebuilt; handover ZIP regenerated.

## 80. Splice Lab presentation demo (2026-12-05). Status: COMPLETED (deliverable, not an experiment)
* **What:** an interactive demonstration of behavioural faithfulness (live GPT-2 SAE splicing with identity and
  norm-matched random-error controls) embedded in verified, precomputed results for the other three properties.
  Branch `demo/splice-lab` (worktree of this repository, from `origin/main` e28dcd3). Plan:
  `docs/2026-12-05_DEMO_FRONTEND_BACKEND_PDF_PLAN.md`; tracker: `splice_lab/PROGRESS.md`.
* **Evidence status:** no new scientific claim. The backend must reproduce existing validation results (Phase 0,
  R2/R4 ladder, IMP-L) before it may serve outputs; all displayed research numbers come from committed result files.
* **Phase 0 finding (verification design):** two independent research evaluations of the same 27 base SAEs agree to
  |ΔΔCE| <= 2.3e-5 and |ΔKL| <= 5e-6, so the backend-reproduction tolerance is set to 1e-4 (tighter than the plan's 5e-4).
  The single-draw norm-matched random-error ΔCE differs between those runs by up to 25 % at L1 (different draws), so the
  live control averages several draws.
* **Outcome (2026-12-05).**
  * **Verification gate:** passed on validation rows only.
    * All 123 served checkpoints reproduce their research spliced ΔCE and KL within 2.3e-5 and 8.5e-6 nats through
      the live request path.
    * The norm-matched random control reproduces Phase 0 exactly.
    * The identity control is exactly 0.
    * Warm p95 latency is 133 ms.
    * Report: `splice_lab/data/verification_report.json`.
  * **Frontend:** a six-section site, with 21/21 browser checks passing (live, recorded fallback, laptop layout,
    forwarded port).
  * **PDF:** `splice_lab/pdf/main.pdf`, 6 pages. All 516 numbers are generated from verified data, and 143/143
    traceability checks pass, including cross-checks against the manuscript tables.
  * **Labels:** Gemma post-manuscript results (M4-G, XC-2, XC-3) are shown separately and labelled as such.
  * **Evidence status:** no new scientific claim.
* **Fix (2026-12-06): site not loading after an instance reboot.** Evidence status: engineering fix, no scientific
  change.
  * **Root cause:** the instance rebooted at 13:47 and the tmux session with both servers did not survive. VS Code
    port forwarding then failed with `ECONNREFUSED 127.0.0.1:5173` (VS Code server log, 13:56–13:58).
  * **Secondary cause:** during a cold start the backend kept its port closed for about 25 s (imports plus model
    load), so the site showed "backend unreachable" instead of "starting".
  * **Fix:**
    * `server.py` now loads the service in a background thread. `server.py` is not part of the verification hash,
      and the hash and verification are unchanged.
    * The site polls health every 2 s until LIVE, and says "backend is loading GPT-2".
    * New launcher `splice_lab/scripts/start_tmux.sh`.
  * **Measured, cold page cache:**
    * The backend port opens at 6.4 s, reporting `starting` (before: 25.3 s with the port closed). Verified at 26.7 s.
    * The page renders in about 0.4 s, whether or not the backend is up.
    * LIVE at 16.3 s after opening the page during a cold start.
    * Splice latency: about 0.11 s warm, 0.25–0.66 s on an SAE's first use.
    * Browser suite 21/21; backend unit tests 10/10; vitest 6/6.
  * **Not done:** the `@reboot` crontab entry for automatic start was not installed (permission denied); the user has
    to add it.
* **Replaced (2026-12-06): two-model interactive demo.** Evidence status: deliverable; no new scientific claim.
  * **Live inference removed** after an audit. The computation was correct: it matched an independent HF pipeline to
    ≤1e-5. The "near-zero KL" was a display issue: the headline KL excluded the final position, the bars were
    max-scaled, and KL in nats is small for moderate shifts.
  * **Page:** one page, GPT-2 Small and Gemma-2-2B tabs, 16 fixed prompts, without vs with SAE, precomputed by
    `splice_lab/scripts/build_demo_data.py`.
  * **GPT-2** (L8 TopK s42): verified SpliceService plus an independent HF path (max |dp| 7.2e-6). 9/16 same top
    token.
  * **Gemma** (layer 12, Gemma Scope 16k/82, the M6 SAE):
    * M6 code, with the npz SHA equal to M6 V5.
    * A reproduction gate over 64 M6 Pile documents: equivalent to M6 (T4) on ΔCE, KL and top-1, and to the R3 fp32
      reference on ΔCE and KL, using R3's ±0.005 CI test.
    * Top-1 against fp32 is +0.003 (CI upper 0.0058). It is descriptive only, as M6's own run in R3 Q0b was too.
    * The fp32 recompute gives the same top tokens on all prompts. 15/16 same top token.
  * **Observation (illustrative, not a measurement):** running on an A10G (native bf16) instead of M6's T4 changes
    M6's per-document KL by about 0.001 nats per prediction; the mean difference across 64 documents is 0.0002.
* **Replaced again (2026-12-06): live playground.** Evidence status: deliverable; no new scientific claim.
  * Visitors type any prompt. Live inference runs for GPT-2 (L8 TopK s42) and Gemma (layer 12, Gemma Scope 16k/82,
    float32), without vs with the SAE.
  * Per-input metrics, all at the final position: top token preserved, confidence change, KL, reconstruction cosine,
    and relative error.
  * **Verification gates L1–L8 passed** (`splice_lab/data/live_verification.json`):
    * live = verified recordings;
    * independent recomputation ≤ 1e-4 on 12 arbitrary prompts;
    * spliced activations inspected (BOS untouched);
    * bit-identical repeats;
    * the live float32 Gemma code reproduces R3's committed fp32 reference per-document sums to 1.2e-6 relative.
  * **Precision finding (exploratory):** in bf16, Gemma's final-position logits produce exact probability ties. The top
    token differed from float32 on 2 of 12 arbitrary prompts, and shown probabilities differed by up to 1.2 percentage
    points. For per-prompt displays, bf16 is not precise enough to call near-ties; aggregate metrics are unaffected
    (R3 Q0b).
* **Replaced again (2026-12-06): three-architecture playground.** Evidence status: deliverable; no new scientific claim.
  * **Panels:** one per SAE architecture. GPT-2 uses the L8 base s42 ReLU, TopK and JumpReLU SAEs: same layer, width
    and seed, with L0 134.9 / 128 / 132.5, matched within 10 %. Gemma has only Gemma Scope JumpReLU; ReLU and TopK are
    shown as not available, because none exists in the project.
  * **Comparison table:** KL, top token preserved and confidence change at the final position; cosine, normalized error
    (`relative_sq_error`) and L0 over the prompt; held-out top-1 in a separate row.
  * **Gates L1–L8 passed:** each GPT-2 SAE equals the verified `SpliceService` (≤ 1.3e-7), and independent paths agree
    within 6e-5.

## 81. Splice Lab paragraph generation (2026-12-06). Status: DONE, local commits only (deliverable, not an experiment)

* **Branch:** `demo/paragraph-gen`, created from 683b1db (the three-architecture playground the user identified as
  their version) with the user's approval; `demo/splice-lab` is untouched. Local commits only.
* **Startup fix:** a prediction sent while Gemma-2-2B was still loading took ~48 s (measured) and the page had no
  request timeout. The page now waits until both models have loaded and requests time out with a message.
* **Planned:** greedy paragraph generation (64/128/256 tokens) for the original model and every available SAE, with
  the SAE applied at every non-BOS position under a KV cache; free-running and teacher-forced metrics reported
  separately. Plan and gates G1–G8: `splice_lab/PROGRESS.md`, "Paragraph generation".
* **Evidence label:** deliverable. Generated paragraphs are qualitative and are not evidence of truth-information or
  causal preservation.
* **Backend verified (2026-12-06):** gates G1–G8 passed on run 2 (run 1 failed one pre-registered log-prob tolerance on
  GPT-2 TopK, traced to a TopK feature-set near-tie; Deviation 1, stated as made after the result). 4,491 generated
  tokens identical with and without the KV cache. Gemma 256 tokens in 15.4 s, GPT-2 122 tokens in 10.4 s.
* **Frontend (2026-12-06):** Next token / Full paragraph toggle with 64/128/256, streamed paragraphs in the existing
  cards, the original model's paragraph as reference, free-running and teacher-forced metric groups, labelled recorded
  fallback. Tests: vitest 14/14, backend 21/21, browser 29/29 (every card and metric equals a direct API call).
* **Limitations:** GPT-2 paragraphs stop at its 127-token context; greedy decoding is repetitive (the original model
  too); free-running metrics are descriptive only. Not pushed or merged.

## 82. Splice Lab decoding study (2026-12-06/07). Status: DONE, local commits only (deliverable; exploratory, not a research result)
* **Question:** are the repetitive, often wrong paragraphs caused by greedy decoding, the models, the SAEs or the
  implementation? Plan, gates and selection rule written before implementation (`splice_lab/PROGRESS.md`,
  "Decoding study"; commit cbff782).
* **Implementation verified:** original greedy = Hugging Face `generate` token for token (16/16 prompts × models,
  1,968 tokens); with repetition penalty 16/16 after Deviation 2 (run 1 failed for GPT-2: TransformerLens centres the
  logits and the CTRL penalty is not shift-invariant; fixed by restoring the HF-scale offset, gate R6 max |Δ| 7.6e-5).
* **Findings (exploratory):** repetition comes from greedy decoding of the original models (repeated 4-grams GPT-2
  0.63, Gemma 0.29), and every sampling setting or penalty reduces it; factual errors come from the models (the
  original GPT-2 says Washington "was born in 1776"). Default by the pre-registered rule: top-p 0.9, temperature 0.7
  (tied with top-k 40 at mean rank 3.75; tie rule chose it). It still repeats (0.17 / 0.25) but has the lowest
  cross-model NLL of the sampling settings. SAE paragraphs leave the original after ~1-3 tokens (GPT-2) under every
  decoding, so free-running comparisons are descriptive only; teacher-forced metrics depend on which continuation is
  scored, so compare architectures within one decoding setting.
* **Evidence label:** exploratory; qualitative generation is not evidence of truth or causal preservation.

## 83. Splice Lab public link (2026-12-07). Status: SUPERSEDED by §84 (Modal); Funnel never enabled (deliverable, not an experiment)
* **Goal:** the live playground at a stable public HTTPS address, with no cost. The address is Tailscale Funnel to
  127.0.0.1:8000; the user chose Funnel because a Cloudflare named tunnel needs a paid domain.
* **Done:**
  * public mode (`splice_lab/backend/public.py`): the site is served by the API, with per-visitor rate limits, a cap
    on generations and security headers;
  * the systemd service `splice-lab` (boot start, restart on crash);
  * `demo/paragraph-gen` pushed after an audit;
  * `demo/splice-lab` archived as tag `archive/demo-splice-lab` and verified. The branch and PR #70 are kept at the
    user's request.
* **Verification reports unchanged** (`server.py` is outside both code hashes).
* **Tests:** backend 40/40, vitest 16/16, browser 32/32 against the service build.
* **Next:** the user installs Tailscale and logs in; enable the Funnel; test from outside. Details:
  `splice_lab/PROGRESS.md`, "Public link".
* **Evidence label:** none (no research result).

## 84. Public deployment on Modal (2026-12-07). Status: DONE, local commits only (deliverable, not an experiment)
* **Goal:** a permanent public HTTPS site with live inference that does not depend on EC2, SSH or the laptop.
  Budget approved by the user: $30 credit plus a $20 spend limit.
* **Design:**
  * `web`: CPU proxy and static site;
  * `gpu`: A10G running the unchanged backend in public mode, behind a Modal proxy token and a shared secret;
  * a private volume (10.6 GiB) holding only the cleared GPT-2 L8 SAEs, GPT-2, Gemma-2-2B and the Gemma Scope L12
    parameters.

  One backend change: an opt-in trusted visitor header, with a test.
* **Verification:**
  * API parity with the EC2 backend: 16/16 requests, 1,933 numbers, max abs diff 2.0e-6; all tokens and texts
    identical.
  * Headless-Chrome suite on the public URL: 32/32.
  * Rate limits, input errors, security headers, direct-GPU refusal (401), cold start of about 26 s and scale to zero
    all checked.
  * Deployment and testing cost: $0.46.
* **Tests:**
  * backend 41/41;
  * vitest 16/16;
  * `src/tests` 289 passed, 8 failed. The same failures occur on the base `c1157ca`; no research code was changed.
* **Push:** all commits were scanned for weights, secrets, token values, home paths and restricted artifacts; none
  found. `deploy/modal` pushed and a PR opened into `main` with the user's approval; not merged.
* **Billing safeguards:** at most one GPU, and none while idle; rate limits; at most 2 concurrent paragraphs; timeouts;
  the $30 credit plus a $20 spend limit.
* **Known limitations:** about 25 s cold start; Gemma has the JumpReLU SAE only; limits are per IP; the spend limit
  cannot be read from the CLI.
* **Details:** `splice_lab/deploy/modal/README.md` and `DEPLOY_PROGRESS.md`.
* **Evidence label:** none (no research result).
