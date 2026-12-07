# Research roadmap (as of 2026-11-15; technical freeze 2026-11-22; final deadline 2026-12-08)

Update this file whenever a task starts, finishes, stops, changes plan, or a new outstanding task is identified (`CLAUDE.md` §1).

**Statuses:**
* DONE;
* IN PROGRESS;
* PLANNED (needs approval before starting);
* BLOCKED;
* ABANDONED.

**Priorities:**
* **P0** is needed for the capstone's core claims;
* **P1** strengthens them;
* **P2** is optional or stretch.

**Naming note.** Two sets of names use "Method" letters:
* **The 2026-11-06 gap plan** (`docs/research_gaps_and_plan.md`) used Methods A–F: A recon fine-tuning, B sparsity optimisation, C width, D improved training, E residual SAE, F truth-aware.
* **The experiments that were actually run** use "Method A" (GoT reconstruction + OWT replay) and "Methods B/C" for the **E2E-inspired** objectives.

This roadmap therefore names tasks by content. Gap-plan letters appear as "plan-B", "plan-C" and so on.

## 1. Completed (DONE)

| Item | Evidence | Commit |
|---|---|---|
| Set-up, EDA (OWT, GoT, RepE), Phase-1 Feature 974 | `results/phase1_observations.md`, EDA tables | `070db9b`, `8f3814b` |
| Team-branch pipelines: public-SAE OWT, GoT/RepE stages, Gemma baseline, Pile EDA | unmerged branches [BRANCH-ONLY] | see `EXPERIMENT_CHANGELOG.md` |
| In-house OWT SAE pipeline; 1000-step sweep; layer-2/6/10 convergence | `results/openwebtext/` | `8dc0b6e` |
| GoT layer-6 pipeline and final MLP test; RepE pipeline | `results/geometry_of_truth/`, `results/repe/` | `989ea71`, `0d07739`, `0eaad9c` |
| Professor-review corrections, incl. GPT-2 causal test with 200 controls and Gemma steering sweep | `docs/2026-11-04_*` | `2ad0979` |
| 108-run all-layer OWT baseline | `uninterrupted_protocol/all_layers_*` | `9446e56` |
| All-layer GoT/RepE frozen probes; shared metrics; checkpoint registry | `*/all_layer_frozen_probe_evaluation/` | `8919158` |
| Phase 0 splicing and layer-6 bridge | `*/spliced_evaluation/` | `468018c` |
| P1 sparsity-control pilot | `results/openwebtext/p1_sparsity_control_pilot/` | `ef9fec4` |
| Truth-aware audit; corrected truth-aware pilot | audit doc, `truth_aware_pilot/` | `1614be5`, `dcf1486` |
| Method A at layer 6 | `method_a_layer6/` | `ca81ad2` |
| E2E-inspired Methods B/C at layer 6 | `e2e_inspired_layer6/` | `764dcbb` |
| KL-weight ablation, layer 6 TopK (G8, part): verdict INCONCLUSIVE | `kl_weight_ablation_layer6_topk/` | `2c87a6b` |
| Documentation system | `CLAUDE.md`, `docs/RESEARCH_*.md`, `docs/EXPERIMENT_*.md` | `7ffdc70`, `3377116` |
| Repository consolidation for upload: professor-review folders retired (contents verified in the dataset folders), README rewritten, research dependencies pinned, registry rebuilt | `README.md`, `docs/migration_manifest.csv` (`retire_to_backup` rows) | `875bc7f` |
| R1 RepE honesty-preservation fine-tuning, layer 6 (27 runs, validation): ReLU INCONCLUSIVE (primary met, RepE-prompt L0 guard failed), TopK/JumpReLU NOT SUPPORTED | `results/repe/r1_honesty_preservation_layer6/` | `d17bb00`, `211218f` (pre-registration), `d283a49` |
| R2 SAE-in-the-loop honesty-feature clamp, layer 6 (9 base SAEs with all controls, 18 R1 SAEs exploratory; validation): NOT SUPPORTED (descriptive) for all architectures and k; test stage deferred | `results/repe/r2_sae_in_the_loop_steering_layer6/` | `d17bb00`, `b232ce4` (pre-registration), this commit |

| **M6** Gemma Scope SAE reconstruction and splicing on The Pile (Gemma-2-2B, layers 5/12/19): COMPLETED, VALIDATION. Gates V1–V5 pass; H-G1 supported at all three layers (also under Bonferroni) | `results/gemma2_pile/gemma_scope_splicing/` (README §2 Results, figures) | `0dbfc80` (results), `28a7d85`, `167fadb` (documentation); docs merged with #27 on 2026-11-15 (D44; originally D36) |
| **R3** Gemma Scope width × L0 ladder on The Pile (Gemma-2-2B, layers 5/12/19, Tier A: 36 SAEs, 16k–65k): COMPLETED, VALIDATION (Dhruv Rai, D46). H1 SUPPORTED in 7/7 Tier A cells; H2 SUPPORTED in 4/4 bands that formed (none at layer 5); H3 HOLDS ACROSS THE LADDER (36/36, no reversal); Q0b headline WITHIN MARGIN (ΔCE_SAE mean |T4 bf16 − fp32| 0.00267 [0.00218, 0.00319] < 0.005), top-1 agreement BEYOND MARGIN; V6 M6 REPRODUCED WITHIN MARGIN at all three layers. Tier B not run (Deviation 2) | `results/gemma2_pile/r3_gemma_scope_ladder/` (README Section 2, figures) | `de58a2e`, on PR #30 (awaiting Simba's aggregate review) |
## 2. In progress
* **Gemma M6 integration (2026-11-15):** PR #28 documentation reconciled with the merged #27 ledgers (M6 = D44, progress §51 (team numbering plan, 2026-11-21; originally D36 / §43), results summary §25). M6 itself is COMPLETED, VALIDATION (§1, §6). Merge needs the owner's approval and review.
* **R3 (Gemma Scope width × L0 ladder):** PR #30 (`dhruv-gemma-r3`, owner Dhruv Rai). **COMPLETED, VALIDATION (Tier A)**; code implemented and CPU-tested. Separate from M6.
* **R3 Gemma Scope width × L0 ladder (Dhruv Rai; D46; branch `dhruv-gemma-r3`, its own PR, separate from M6's
  PR #28):** COMPLETED, VALIDATION (Tier A; see §1). Pre-registered with Amendment 1 (Kaggle T4 x2),
  Clarifications 1–2, Deviations 1–2 and Amendment 2 (weekly cap 30 h → 45 h).
  * **Status 2026-11-17:** all six runs finished with V10 PASS (K1 7.64 h, K2 8.01 h, K3a 8.85 h, K3b 3.61 h,
    K0F 0.21 h); aggregate, Q0b and SVG figures done; all gates pass.
  * **Deviation 1:** K3 is split into K3a (16k and 32k) and K3b (65k).
  * **Deviation 2:** Tier B (K4–K6) is CANCELLED, because of the 2026-11-22 freeze and the weekly quota. H1–H3 are
    tested on Tier A only.
  * Next: Simba reviews the aggregate tables and gate checks on PR #30 before merge, before the freeze.
  * PR #30's base is changed from `simba-gemma-m6-results` (already merged) to `main` (Instructor Review #9).
* **M0–M5 measurement programme (D23, approved 2026-11-08).** P0.
  * **M0** within-layer reanalysis of existing validation results → `results/shared/m0_within_layer_reanalysis/`. **DONE 2026-11-08** (validation): splice damage tracks reconstruction within layer; truth-readout gap does not (formal pass fragile).
  * **M1** RepE-LM equal-length persona task + gates K1–K7 → `data/repe/repe_lm/`, `results/repe/repe_lm_gates/`. **DONE 2026-11-08:** K1–K7 all PASS (K5 narrowly, 0.701 at L8/L11). M2 and M3 allowed by the gates; awaiting user approval.
  * **M2** four-level information faithfulness (GoT cities + RepE-LM persona/neutral; PCA- and noise-matched references). **DONE 2026-11-08** (validation): no cell Preserved or Readout shifted; GoT frozen collapse mostly noise-like; SAE never better than PCA.
  * **M3** positive-control causal site sweep in original GPT-2. **DONE 2026-11-08:** L1 slot and L11 final selected and confirmed (near-endpoint sites); effect hands over from slot to final token at layers 7–8; T1 not persona-specific.
  * **M4** SAE patch decomposition + feature patches. **DONE 2026-11-08** (validation): reconstruction keeps 93–97 % at L1 slot, 62–68 % at L8/L11 final; effect distributed over ≥ 64 features.
  * **M5** one confirmatory test pass. PLANNED: needs written approval. Must include the RepE-LM test duplicate check (deferred from M1).
* **Instructor Review #8 (2026-11-08) response programme.** P0. Issue matrix: README §7–§9 and §14; review text read from
  the project board (ticket "Instructor Review #8 — 2026-11-08").
  * **IMP-L** multi-layer improvement: OWT-only control, Method A and output-KL (E2E-B) fine-tuning at layers 3, 8 and 9,
    3 architectures × 3 seeds, L0 guards, CIs → `results/geometry_of_truth/multilayer_finetune/`. Due at the 11-10
    session. **DONE 2026-11-09 (VALIDATION):**
    * Method A truth criterion met in 4/9 cells. The frozen-probe gain is not matched by re-trained readers.
    * Output-KL behaviour is creditable in 5/9 cells; in the other 4/9 (ReLU and JumpReLU at layers 8 and 9) the L0
      guard failed.
    * Output-KL truth regressed at L3 ReLU and L3 TopK.
  * **IMP-L follow-ups.** PLANNED, not approved:
    * an L0-matched output-KL variant for ReLU/JumpReLU at deeper layers (controller strength), as a new pre-registration;
    * more seeds for the 5 Method A cells where the direction is consistent but the 2 sd rule fails.
  * **Priority set by the user on 2026-11-09:** E3 first, then E2, then E1. Each one needs the user's approval of its
    pre-registration (hypotheses, comparisons, metrics, GPU estimate, training requirements) before anything runs.
  * **E3** causal preservation (M4 protocol, L8 final) of the 27 IMP-L layer-8 fine-tunes plus the 9 base SAEs.
    **DONE 2026-11-10 (VALIDATION):**
    * Method A NO IMPROVEMENT 3/3;
    * output-KL TopK NO IMPROVEMENT;
    * output-KL ReLU/JumpReLU NOT CREDITABLE (gains of +0.018 to +0.022 only with L0 drift).
    `results/repe/e3_finetuned_causal_preservation/`.
  * **RLM-RP** RepE-LM representation preservation and robustness, 216 SAEs. **DONE 2026-11-10 (VALIDATION):**
    * the persona loss is real (re-trained gap; 2–3× the noise reference);
    * the H−U difference is distorted;
    * Method A has no effect;
    * output-KL gives tiny gains with more active latents.
    `results/repe/repe_lm_representation_preservation/`.
  * **NEW (from E3/RLM-RP), PLANNED, needs approval:** an L0-matched output-KL variant (G8/S4) is now the only way to
    test whether output-KL improves causal faithfulness. A stronger controller, or TopK-only with more seeds; TopK's
    per-SAE E3 CIs (±0.06–0.09) need more pairs or seeds to detect changes below about 0.03.
  * **NEW, PLANNED:** a minimum-detectable-effect statement for E3/M4 (Review #8 critique 3), from the existing
    bootstrap CIs; no new run.
  * **Independent review 2026-11-10 (`docs/2026-11-10_independent_research_review.md`). PROPOSED, none approved; each
    needs a pre-registration and the user's approval:**
    * **Status 2026-11-10 (D29, RESEARCH_PROGRESS §34): R1, R2, R4, R5 and R7 DONE.** R3 (Gemma) is planned, not
      run (D30). R6 is not run and stays recommended.
    * **R1 (essential):** run E2 (res-jb external anchor) unchanged. **DONE**: conclusions transfer (E2 README §2).
    * **R2 (essential):** data-scaled retraining. Streaming trainer, about 100M OWT train tokens, width 12,288,
      TopK+AuxK / JumpReLU-STE / ReLU-L1, L0 64 and 128, layers 1/8/11 × 3 seeds, random-frozen-decoder control;
      then the full ladder. About 4–6 h GPU plus about 1 day of engineering. **DONE** (L0 128 only; the modern
      JumpReLU was abandoned in the pilot): reconstruction and behaviour gains confirmed on TEST (M5).
    * **R3 (essential):** Gemma-2-2B ladder with Gemma Scope 16k SAEs at about 3 layers and several published L0s.
      The RepE-LM prompts must be re-tokenised and the K1/K2 gates re-run for Gemma first. Load Gemma via HF bf16 on
      the GPU (TransformerLens CPU loading exceeds 15 GB RAM). About 4–8 h GPU.
    * **R4 (recommended):** short KL+MSE fine-tune only at fixed L0 (TopK/BatchTopK; JumpReLU with an explicit L0
      constraint), with an MSE-only control. **DONE** (TopK, L8/L11): ΔCE −16 to −17 % confirmed on TEST; causal
      regression at L11 (validation).
    * **R5 (recommended):** a supervised rank-k causal skyline (DAS-style) and a random-decoder lower bound at the L8
      final site. **DONE** (all three M4 sites; the random decoder is in R2).
    * **R6 (recommended):** a real-activation-direction perturbation reference for M2 (arXiv 2410.12555).
    * **R7 (essential):** M5, after the protocol is frozen. **DONE 2026-11-10** (`results/shared/m5_confirmatory_test/`).
    * **Not recommended:** LoRA on the model; more fine-tuning of the current SAEs; Gemma SAEs from scratch;
      transcoders.
  * **E1** TopK at task-level matched L0, at layers 1, 8 and 11 on GoT cities and RepE-LM persona. 36 new TopK SAEs
    (12 k* × 3 seeds, k* from TRAIN prompts); about 1.2 h GPU; no OWT test evaluation. **DRAFT PRE-REGISTRATION** in
    `results/shared/e1_task_l0_matched_topk/README.md`; awaiting approval.
  * **E2** public `gpt2-small-res-jb` reference at layers 8 and 10 (both cached; no download; layer 6 dropped). No
    training; about 25–40 min GPU. **DONE 2026-11-10** (approved under the full execution approval; layers 1 and 11
    added as an extension).
  * **Team coordination (NEW).** Branch `simba-method-a-multilayer` duplicates IMP-L under the same script numbers (22/23),
    and it uses layer 5 instead of layer 3. Agree on one experiment, and renumber, before either merges. Open PRs #20, #21
    and #24 delete files this branch cites.
  * **Paper** in `research_paper/Latex/` with the verified M0–M4, IMP-L, RLM-RP and E3 tables and figures (all generated). IN PROGRESS: compiles (29 pp, 0 overfull boxes, 0 undefined references); figures deterministic. Improvement section 10b, with M5, E2, R2, R4 and R5, added 2026-11-10 (37 pp, clean). 2026-11-13: PCA-CM section, MDE statements and the L8 caveat added (40 pp, 0 undefined references); the pipeline diagram exists in `architecture/diagrams/`. Remaining placeholders: E1; the per-experiment command list for the older experiments.
  * X0 (S8, token exposure within R2 runs): DONE 2026-11-21 (VALIDATION; not saturated at 50M; §57); `results/openwebtext/r2_scaled_saes/scaling/`.
  * **Repository items from Review #8:** SVG/PDF figures (F7), `.drawio` source + `.svg` (F8), CI on `main`, logging in
    new code (G12; pre-registered scripts are not edited, so their recorded hashes stay valid), AxBench/SAEBench/Paulo et
    al. in the bibliography, progress reports since 09-29, presentation decks, PR merge plan (#16, #17, #20, #21, #22,
    #24), minimum detectable effect statement. PLANNED.
  * **Push and PR** of the local commits after `33dcb9c` (R1, R2, M0–M4, IMP-L). **Push DONE 2026-11-12** (`875bc7f..b927f27` and the cleanup commits); new PR to `main` prepared as a draft (PR #23 from this branch was already merged). Review package:
    `docs/2026-11-09_review_package_sae_research.md` (M0 re-run and paper regeneration verified byte-identical on a
    clean export). Needs user approval and an independent
    teammate review with a reproducibility check before merging.
* **R1 / R2:** reclassified HISTORICAL (D23). Their deferred test passes are not planned.
* **R1/R2 history (validation complete, see §1):** R1 §6 test pass, R1-L0 variant, R2 test stage, R2 follow-ups and the held-out-wording set were open follow-ups; all are superseded by M1–M4 (D23) and are not planned.
* **Audit finding:** validation statement 326 near-duplicates train statement 589. Excluded from R1/R2 and M1.

## 3. Outstanding GPT-2 tasks (PLANNED)

| ID | Task | Why | Priority |
|---|---|---|---|
| G1 | **Converged EV-vs-L0 frontier** (targets 16–256, 15k+ steps), with the P1 controller (plan-B) | Sparsity matching at other L0 values; architecture ranking at low L0 | P0 |
| G2 | **JumpReLU ablation:** threshold initialisation vs controller changes, layers 2/6/10 × 3 seeds (P2a); 30k-step convergence check (P2b) | Attribute P1 gains; validation EV still rising at 15k | P1 |
| G3 | **Training improvements** (plan-D): LR schedule, activation normalisation, dead-latent tracking and resampling | Dead latents up to 85 % (JumpReLU, early layers); not converged | P1 |
| G4 | **Published JumpReLU estimator / kernel-STE.** The kernel-STE training script is missing (only checkpoints exist). Re-implement, or label the result unreproducible | The surrogate JumpReLU is not the published method | P1 |
| G5 | **Width sweep** {1536, 3072, 6144, 12288} at layers 2/6/10 (plan-C) | Deep-layer headroom (H1) | P1 |
| G6 | **Residual two-stage SAE** vs a single SAE of the same total size (plan-E; not implemented) | Reconstruction improvement | P2 |
| G7 | **Method A replication:** more seeds, separately pre-registered; extend to layers 2 and 10 | H3; Method A narrowly missed its criterion | P0 |
| G8 | **E2E-inspired follow-up:** L0 control that holds under the KL term for ReLU/JumpReLU; replication of the TopK success; Method A + small-KL combination. *TopK layer-6 KL-weight ablation DONE (inconclusive: no truth trade-off between A and B; behaviour saturates by w = 0.25).* Remaining: ReLU/JumpReLU once S4 is solved; more seeds; w < 0.25 only if pre-registered | H4; the pre-registered longer-budget flag for ReLU/JumpReLU | P1 |
| G9 | **Public-SAE baselines under our pipeline** (`gpt2-small-res-jb`; v5-32k TopK): reconstruction, frozen probes, splicing at matched layers | External reference for the in-house SAEs | P1 |
| G10 | **AlignSAE-style concept latent** (proposed in the 2026-11-04 report §G; not implemented) | Alternative to the abandoned linear-teacher truth-aware fine-tuning | P2 |
| G11 | **Layer-0 JumpReLU fix:** threshold learning rate, dead-latent revival | H5; one unmatched baseline run | P2 |

## 4. Sparsity-matching corrections (PLANNED)

| ID | Correction | Current state | Priority |
|---|---|---|---|
| S1 | **ReLU L0 overshoot** (2–6 % above 128 in baselines). Use the P1 controller (anneal + freeze) for all new runs and report L0 error per run | P1 reduced it to 1–4.5 % | P0 |
| S2 | **Matched comparison via the EV-vs-L0 curve:** interpolate at equal L0 instead of relying on ±10 % (from G1) | Close calls (e.g. layer 2 ReLU ≈ JumpReLU) are unresolved | P0 |
| S3 | **Prompt-specific L0.** Matching is defined on OWT, but on GoT prompts ReLU uses 66, TopK 128, JumpReLU 46 latents, and on RepE 163 / 128 / 179. Report it as a covariate, and test whether truth/honesty gaps change when compared at equal *prompt* L0 (for example TopK with k matched to the other architectures' GoT L0) | Unaddressed; confounds every GoT/RepE architecture comparison | P0 |
| S4 | **L0 drift under KL objectives** (E2E ReLU/JumpReLU +5–11 %): a controller with a stronger or faster response, or a hard L0 constraint | Guard failed | P1 (with G8) |
| S5 | **Layer-0 JumpReLU unmatched run** (seed 42, L0 73.6): fix (G11) or document as an architecture failure mode | Excluded from rankings | P2 |
| S6 | **Fine-tune sparsity:** the historical fine-tunes (`sae_finetuning/layer_6_*`) are not matched (ReLU 65 → 144 on GoT). Never cite them as matched; all new fine-tunes keep the ±5 % guard | Documented | DONE (rule) |

## 5. Causal intervention and steering experiments (PLANNED)

| ID | Experiment | Why | Priority |
|---|---|---|---|
| C1 | **Pre-registered causal test (200 controls) on the uninterrupted SAEs at several layers** (e.g. 2, 6, 10) | It currently exists only at layer 6 with the historical SAEs | P0 |
| C2 | **Causal test on the improved SAEs** (Method A, E2E TopK) vs their bases, same protocol | Does improved faithfulness change causal results? | P0 |
| C3 | **SAE-in-the-loop feature interventions:** encode → clamp or ablate feature → decode + error term | First run as R2 (layer 6, RepE honesty, validation, 2026-11-08): NOT SUPPORTED. Other layers, datasets and ablation-type edits not run | P0 |
| C4 | **GoT causal test**, e.g. patching or steering on `cities` statements with true/false preference as outcome (the only GoT set with a behavioural signal) | No GoT causal evidence exists | P1 |
| C5 | **Stronger GPT-2 honesty behavioural task:** the persona effect at the final token is only ~0.02 nats; GPT-2's honesty effect on the next statement token is about 0 | Current RepE behavioural outcome has little power | P1 |
| C6 | **Multiple-comparison handling** (BH across SAE comparisons) and power statement in every causal report | 27 SAE comparisons can't reach Bonferroni with 200 controls | P1 (rule) |
| C7 | **Gemma steering at full power:** 200 controls per strength (currently 20); other layers; `neg_cities` and numerical sets (the original `neg_cities` run crashed) | Current Gemma result is descriptive | P1 |

Activation splicing (Phase 0) is behavioural faithfulness, not steering. Keep it separate in all reports.

## 6. Outstanding Gemma-2-2B tasks

| ID | Task | Status | Priority |
|---|---|---|---|
| M1 | Activation extraction pipeline (HF bf16 backend, since TransformerLens is OOM-killed on the 15 GB-RAM host); GoT/RepE final-token caches; grouped splits | PLANNED | P1 |
| M2 | Original-activation truth/honesty probes per layer (frozen-probe protocol). The `aditi` layer table used a leaky row split, so it must be redone with grouped splits | PLANNED | P1 |
| M3 | **Gemma Scope SAE baselines** (JumpReLU; ~8 GB download, ~3–4 h by the 2026-11-06 estimate): reconstruction, frozen-probe gaps, splicing at chosen layers | Reconstruction + splicing part delivered by M6 (DONE 2026-11-12, VALIDATION, D44). Remaining (frozen-probe gaps, RepE-LM) PLANNED (D30): load Gemma with HF bf16 (7.3 GB VRAM, 7.7k tok/s); port the ladder to HF hooks; re-tokenise RepE-LM and re-run its gates; disk has 97 GB free | P0 (next) |
| M4 | Gemma steering with 200 controls (C7) and a context-matched direction across layers | PLANNED | P1 |
| M5 | Gemma version of the best GPT-2 improvement. Per D30: R2-recipe TopK/BatchTopK at one middle layer (100M tokens; about 3.6 h activation generation per pass), the full ladder, R5 skyline, optional R4 KL as a behaviour-only add-on. Not Method A. | PLANNED | P1 |
| M6 | **Gemma Scope SAE reconstruction and splicing on The Pile:** Pile validation sample (512 eval + 64 reference docs) → Gemma-2-2B `resid_post` at layers 5/12/19 → pinned Gemma Scope width-16k residual SAEs → reconstruction metrics → splicing (ΔCE, KL, top-1, loss recovered) vs norm-matched random error, mean ablation, identity. Pre-registration `results/gemma2_pile/gemma_scope_splicing/` (D44) | DONE (2026-11-12; COMPLETED, VALIDATION; results `0dbfc80`; H-G1 supported at 5/12/19). Follow-ups in §2 | P0 (team plan: technical contribution before the freeze) |
| R3 | **Gemma Scope width × L0 ladder on The Pile** (54 published SAEs at layers 5/12/19; same sample and controls as M6). PR #30, branch `dhruv-gemma-r3` | COMPLETED, VALIDATION (Tier A); code implemented and CPU-tested. Not part of M6 | set by the owner (Dhruv Rai) |
| R3 | **Gemma Scope width × L0 ladder on The Pile** (named R3 on `sae-research`): M6's sample, data and controls; 54 pinned SAEs (Tier A 36, Tier B 18; 1M excluded) at layers 5/12/19; H1 L0 within width, H2 width at matched L0, H3 H-G1 across the ladder, Q0b T4 bf16 vs fp32. Pre-registration `results/gemma2_pile/r3_gemma_scope_ladder/` (D46); branch `dhruv-gemma-r3` | COMPLETED, VALIDATION (Tier A, 36 SAEs; see §1). Tier B (K4–K6) not run (Deviation 2, D46). Awaiting aggregate review on PR #30 | P1 |
| R3b | **RepE-LM prompts re-tokenised for Gemma and the K1/K2 gates re-run** (the part of `sae-research`'s R3 not covered by the ladder) | PLANNED; needs its own pre-registration | P2 |

## 7. Final cross-model and cross-condition comparison (PLANNED, P0)
* **X1. Cross-condition faithfulness table** (proposal Phase 6), crossing:
  * layer × architecture (× model, where available) × metric category: reconstruction, representation preservation, behavioural splicing, causal, steering;
  * all at matched sparsity (S2, S3);
  * each cell with its evidential status.
* **X2. GPT-2 vs Gemma-2-2B comparison**, restricted to conditions that are actually comparable: same datasets, frozen-probe protocol, comparable relative depth. State explicitly which cells are missing.
* **X3. Final pre-registered TEST evaluation** of the selected configurations (all layers, 3 seeds). Test splits are used once, after all selection is finished. The GoT layer-6 test split has already been scored twice for the historical fine-tunes, so pre-register a plan for that.

## 8. Final capstone deliverables (deadline 2026-12-08 per `proposal.md`) (PLANNED, P0)

| ID | Deliverable | Current state |
|---|---|---|
| F1 | **Final report** (`reports/Latex_report/main.tex`; due 2026-12-05) | **DRAFT COMPLETE — committed as efd131a, pushed to report/final-capstone-report, and submitted for independent team review in PR #65. Awaiting peer review, CI validation and merge into main.** Comprehensive record (103 pages after the presentation cleanup) built from the `66af595` manuscript LaTeX, the `ff83215` manuscript and committed results; claims ledger 334/334 pass; 44/44 citations verified online. Open: team confirmation of contribution statements; instructor confirmation of the R4 layer-8 percentage (17.4 % / 17.0 % committed vs 17.7 % suggested). See `docs/RESEARCH_PROGRESS.md` §72 |
| F2 | Methods and results drawn from `docs/RESEARCH_PROGRESS.md` and `docs/EXPERIMENT_RESULTS_SUMMARY.md`; figures from `results/*/figures/` (vector formats) | DONE within F1 (vector figures copied or generated from committed results) |
| F3 | Journal submission | Not started |
| F4 | Final presentation slides (`presentation/`), poster, recorded video, 1-minute project video | Not started. The 2026-10-20 preliminary slides are not in this branch |
| F5 | Tableau dashboard (proposal "Planned Tableau Visualization") | Not started; optional scope |
| F6 | Progress reports for the current weeks (`reports/Progress_Report/`) | Last on this branch: 2026-09-29; 2026-10-25 only on `origin/dhruv` |

## 9. Missing baselines and controls (cross-reference)

| Missing item | Task |
|---|---|
| Converged sparsity sweep | G1 |
| Width other than 3072 | G5 |
| Published JumpReLU | G4 |
| Public-SAE baselines under our pipeline | G9 |
| Gemma SAEs | M3, M6 |
| Prompt-level sparsity matching | S3 |
| Causal tests beyond layer 6 / on new SAEs | C1, C2 |
| SAE-in-the-loop interventions | C3 |
| GoT causal test | C4 |
| Stronger honesty behaviour | C5 |
| Seed replication of close calls (Method A, E2E TopK, KL-weight ablation; truth-gap seed sd ≈ 0.02) | G7, G8 |

## 10. Abandoned or superseded
* **Linear-teacher truth-aware fine-tuning in its current form:** abandoned (`RESEARCH_DECISIONS.md` D16).
* **Superseded or invalid** (see `docs/results_registry.md`):
  * earlier "SAE steering" correlations;
  * re-trained-probe faithfulness;
  * `architecture_summary.csv`;
  * warm-start/resume cross-layer runs;
  * Gemma row-split baseline.
* **Method A layers 5/6/9 extension** (`simba-method-a-multilayer`, `28ad5cf`/`b64e6ed`/`7f2557b`): EXCLUDED from the
  final scope before the 2026-11-22 technical freeze (`RESEARCH_DECISIONS.md` D45, 2026-11-16).
  * Status: unmerged exploratory validation work, branch-only and not cited.
  * Reasons: the criterion was met in 1/9 cells; layer 6 duplicates existing evidence; the layer-9 disagreement with
    IMP-L is unresolved; there is no re-trained-reader analysis.
  * Reconciling the two pipelines is out of scope.

## 11. Housekeeping awaiting approval (not to be done without explicit approval)
* ~~Deleting `results/professor_review_corrections/`, `scripts/professor_review/`, `src/tests/test_professor_review.py`~~ **DONE 2026-11-07** (approved by the user): retired to `../backups/2026-11-07_retired_professor_review_folders/` after hash verification; Git history keeps the tracked files. The two `.bak` files remain on disk, now gitignored; deleting them still needs approval.
* **Back up the EC2-only checkpoints** (about 9 GB of `*.pt`, plus activation caches). Only the 2026-11-06 pre-migration tarball exists; checkpoints created after it (all-layer baseline, P1, truth-aware pilot, Method A, E2E, KL ablation) have no off-machine copy.
* Pushing `sae-research` to GitHub.
* Merging or archiving the unmerged team branches (`dhruv`, `simba-*`, `aditi`), and bringing the 2026-10-25 report and CI from `origin/dhruv` into this branch. **Do not merge** without approval.

## 2026-11-10 additions (GPT-2 improvement phase)
* **RepE-LM test split:** build test prompts from the held-out persona statements, with the M1 duplicate check, so
  that persona, RLM-RP, M4 and R5 results can be confirmed. Not started. P1.
* **R6 real-direction noise reference for M2:** still recommended. Not run. P2.
* **R2 scaling ladders** (10M/25M/50M checkpoints, descriptive): deferred until after M5; not yet run. P2.
* **Task-level L0 for BatchTopK/ReLU** is unmatched on RepE/GoT prompts (141–216 vs 128); E1 still addresses this. P2.

## 2026-11-10 additions (final defense audit, `docs/final_defense/EXPERIMENT_AUDIT.md`)
* **Isolate token count from recipe:** evaluate the existing R2 10M/25M/50M checkpoints with the ladder on
  VALIDATION. No training needed. P1 (this raises the existing P2 item, because "longer training" is otherwise
  unanswerable).
* **Random-decoder replication:** more frozen-decoder seeds (currently n = 1), because it ties or beats trained SAEs
  on GoT SAE − PCA. P1.
* **Process:** freeze protocols in a separate committed file before any future test pass (D31). Rule.
* **Off-machine backup of the R2/R4 checkpoints** (in addition to §11). P0 before the deadline.

## 2026-11-12 additions (GPT-2 audit and improvement plan, `docs/2026-11-12_gpt2_audit_and_improvement_plan.md`)
All PLANNED, none approved; each needs a pre-registration and the user's approval. GPT-2 only (Gemma: teammate).
* **H1 RepE-LM test split** (raises the 11-10 P1 item to P0): every persona/causal claim is VALIDATION without it.
* **T1 GoT measurement upgrade** (P0): minimum detectable effect from existing bootstrap arrays (discharges the open
  MDE item); paired per-statement SAE comparisons; inference-time task-L0-matched TopK; cities → neg_cities transfer.
* **X0 data-scaling ladder** on the existing R2 10M/25M/50M checkpoints (P0; supersedes the 11-10 "isolate token
  count" item; checkpoints are mid-schedule, disclose).
* **X1 inference-time coefficient optimisation** (scale / support refit / pursuit at fixed L0) on R2 and old SAEs (P0).
* **X2 ReLU shrinkage fine-tune** (scale or decoder only), conditional on X1's fitted scale (P1).
* **H2 contrast-consistent fine-tune at fixed L0** (R2 TopK, L8/L11; raw-Δ loss, no probe; held-out templates) (P1).
* **I1 KL × contrast factorial** at fixed L0 (P1, after H2).
* **X3 modern JumpReLU pilot** (fixed λ / Anthropic 2025 loss / BatchTopK init), time-boxed (P1).
* **R5 feature-patch arm on R2 SAEs** (P2; R5 used old SAEs only).
* **M6 test pass** (GPT-2 label from the 2026-11-12 audit plan; planned, not run; unrelated to the completed Gemma M6 experiment in §6) after a protocol freeze committed before the run (D31).

## 2026-11-12 additions (documentation cleanup)
* DONE: curated docs (`docs/{research_overview,methodology,experiment_history,results_summary,limitations_and_future_work}.md`), neutral renames, archive log, README navigation and reproduction commands.
* OPEN: off-machine backup of about 10 GB of R2/R4 checkpoints and the activation caches (still P0; Git does not hold them).
* OPEN: teammate review of the draft PR (requested from two teammates); merge needs their review and the user's decision.

## 2026-11-13 additions (audit remediation; register in `docs/remediation/issue_register.md`)

* DONE: PCA-CM, the capacity-matched PCA reference (S1), VALIDATION only; `results/shared/pca_capacity_matched/`.
* DONE 2026-11-13: H1 RepE-LM TEST pass (`results/repe/repe_lm_test_evaluation/`).
  * HT2 confirmed.
  * HT1 and HT3 are not confirmed; only their C1 cells are.
* DONE 2026-11-13 (D36, user-approved): paper and curated docs revised with the H1-TEST verdicts. The L8 causal gain
  is "confirmed for TopK; not confirmed for BatchTopK vs JumpReLU".
* OPEN (P2): the N3/N4 neutral frames leak slightly at L8/L11 (0.56). A future test-only template set should check
  neutral-floor calibration on TRAIN first.
* DONE 2026-11-21 (SIL, `results/repe/sae_in_the_loop_mediation/`; gate passed; MEDIATED by rule but negative control also passes → specificity INCONCLUSIVE; §58, D49). Originally PRE-REGISTERED 2026-11-13: a mediated SAE-in-the-loop test. Earlier proposal text: An edit at layer ℓ with SAEs spliced at
  ℓ+1…ℓ+k, so that the effect must pass through SAE nonlinearities (D33).
* DONE (VALIDATION): PCA-CM. Paper and curated docs revised with the user-approved wording (D34, 2026-11-13).
* DONE: sensitivity/MDE analysis, now in the paper (§statistics, §causal, §discussion, §limitations) (D35).
* DONE 2026-11-22: PCA-CM-T test confirmation (`results/shared/pca_capacity_matched_test_protocol/`): P1 confirmed; P2 1/3; P3 4/8 (§60, D51).
* PLANNED (needs a new pre-registration): capacity-matched PCA for the RepE-LM persona task; a test-split
  confirmation of PCA-CM (GoT test rows were previously exposed, D31, so it would be labelled accordingly).
* OPEN: off-machine backup (needs a destination); linking the commit email; posting the drafted replies
  (`docs/remediation/review8_response_draft.md`); the team merge order.

## 2026-11-13 audit follow-up (AUDIT-SENS, §44–45 of the journal)

* DONE: verified same-volume checkpoint backup (656 files, 21.7 GB).
* OPEN (P0, BLOCKED): off-machine backup. No destination or credentials on the host; needs a destination from the user
  (S3 bucket, external drive or institutional storage). D37.
* DONE: S1–S6 sensitivity analyses (`results/shared/audit_sensitivity/`); conclusions revised (D38).
* NEW (P1, needs a pre-registration): per-polarity GoT re-analysis of the SAE gaps (S4 shows pooling hides early-layer
  truth).
* NEW (P1, needs a pre-registration): any future confirmatory test must include statement and document sampling in its
  interval (S1); 3 seeds alone cannot support cell-level confirmation of small effects.
* NEW (P2): report architecture rankings on task prompts only at matched task L0 (S3).
* NOT PLANNED without approval (training): R2-recipe SAEs at more layers; a valid JumpReLU (X3); Gemma Scope baselines.

## 2026-11-14 (TSP)
* IN PROGRESS: TSP truth-subspace diagnostics (done) and pilot (R2 TopK L8, validation only; §46 of the journal).
* NEW (P1): corrected JumpReLU pilot (fixed λ with warm-up, ε and θ₀ rescaled to the E‖x‖² = 768 input scale,
  threshold lr / parameterisation per the paper). The R2 failure is traceable to recipe differences, not the
  architecture.
* NEW (P2): R4 "compensation" follow-up: constrain the persona-contrast error (T_err) during KL fine-tuning.
* DONE 2026-11-14: TSP pilot (validation): NOT SUPPORTED by the frozen rule; consistent 3/3 direction, specific,
  cost-free (D39).
* NEW (P1, needs a pre-registration): TSP replication with ≥ 5 seeds and a held-out-template truth set (e.g. GoT
  `sp_en_trans`/`companies`-style sets, or new city templates), plus L11 and BatchTopK; include the ctrl
  (task-replay) arm and an OWT-only cost check.
* DONE 2026-11-14: TSP-VERIFY. Pilot numbers reproduced independently; verdict confirmed; concerns recorded (D40).
* SUPERSEDES the "≥ 5 seeds" replication item above. PROPOSED (P1, awaiting approval): TSP-R (design in
  `docs/2026-11-14_tsp_verification_and_replication_design.md`).
  * DONE 2026-11-15 — Phase 0 (DEV only; `replication_phase0/`).
    * Eligible: companies and common_claim. Ineligible: counterfact (across relations), sp_en, conj/disj.
    * common_claim has no headroom. The random-effects P2 is infeasible.
    * Amendment proposed (D41): P1 becomes the sole primary; companies a secondary; common_claim an enhancement
      check.
  * DONE 2026-11-15: TSP-R Phase 1 pre-registration frozen (D42; `replication/`).
  * DONE 2026-11-15: TSP-R Phase 1 (D43). Cities: SUPPORTED (meaningful), truth-specific, linear and nonlinear;
    TRADE-OFF qualifier (imprecise persona/M4 guards); no transfer to companies / common_claim / counterfact.
  * NEW (P1, needs a pre-registration; no training): paired per-item persona/M4 guard re-evaluation of the existing
    TSP-R fold-0 checkpoints.
  * NEW (P2, needs a pre-registration): multi-family truth subspace for transfer (Q2), evaluated on the locked
    fresh-family TEST splits only after a new DEV-based design.
  * DONE: checkpoint-registry families for `replication/checkpoints/` and `r2_tspr_base_seeds/`.
  * Phase 1 (≈ 10–13 h): 8 base seeds (5 new R2 TopK L8) × 5 arms (ctrl / tsp / rand / pca / label-permuted S) ×
    3 folds.
* NEW (P2, after TSP-R): multi-family "universal" truth subspace (general + polarity directions), separately
  pre-registered.
* NEW (P2): minimal-pair difference-preservation loss (no fitted direction) as an exploratory nonlinear alternative.

## 2026-11-15 additions (dead-latent audit)

* DONE (descriptive audit; instructor request of 2026-11-10): dead-latent fraction for every base and R2 GPT-2 SAE.
  * Covered: 108/108 base SAEs, 36/36 trained R2 SAEs, and 3 frozen-random-decoder baselines (separately).
  * Outputs: `results/shared/dead_latent_audit/`, `docs/DEAD_LATENT_AUDIT.md`.
  * Not a headline result. It quantifies the "dead latents" motivation of G3/G11, which stay PLANNED.
* DONE: appendix transcription correction, JumpReLU alive latents 469–2,947 → 469–2,941.
* OPEN (optional, not requested): whether the paper should cite the audit, for example one sentence in the appendix.
  Needs the user's decision.

## 2026-11-17 additions (PR #31 reviewer integration)

* DONE in #31 (manuscript only; results stay on PR #35): H1-TEST (§7.3, Table `t_h1test`), AUDIT-SENS (Appendix
  "Audit Sensitivity Analyses", `sec:audit`), TSP (§7.5, validation, confirmatory, TRADE-OFF qualifier), the S2
  persona wording and the S3 task-level-L0 caveat; `docs/plain_summary.md` S5 sentence corrected.
* DECIDED (numbering, agreed on PR #31): #35 keeps D36–D43 and progress §43–§50; M6 = D44 / §51; this PR = D45 /
  §52–§53; R3 (PR #30) reserved as D46 / §54 / results summary §27.
* Merge order: #31 → #30 → #35. Until #35 merges, the paper cites three result folders that are only on
  `sae-research` (marked in Table `tab:evidence`).
* OPEN: M6 figures in vector format (Review #9 F7), not part of this pass.

## 2026-11-21 (X2 fairness audit: GPT-2 vs Gemma-2-2B; analysis only, no experiment run)
Audit of which GPT-2 and Gemma results can be shown side by side. Gemma evidence on teammates' branches, read with
`git show` only: M6 Gemma Scope splicing (`origin/main`, `results/gemma2_pile/gemma_scope_splicing/`) and the R3
width/L0 ladder (`origin/dhruv-gemma-r3`, unmerged).
* **Comparable now (descriptive side by side only, no ranking):** the within-model ratio ΔCE_SAE / ΔCE_random and the
  H-G1 direction (Gemma 36/36 SAEs; GPT-2 "most runs", ratio 0.76–2.89 per run); the L0 → ΔCE trend within each model.
* **Not comparable (must not be ranked):** raw ΔCE/KL in nats (different vocabularies, base CE, context 128 vs 1024);
  EV across models (OWT vs Pile, different depths); architectures (Gemma Scope is JumpReLU only, and our JumpReLU is
  the weakest-validated arm); seed sd (GPT-2) vs document bootstrap (Gemma); Gemma L11 GoT-cities steering (no SAE,
  20 controls) vs GPT-2 L6 RepE honesty causal test (200 controls).
* NEW (P0): **X2a, sync Gemma evidence into `sae-research` docs.** `RESEARCH_DECISIONS.md` D1, `results/gemma/README.md`
  and `docs/final_defense/*` still say "no Gemma SAEs" although M6 is on `main`; R3 needs a team review/merge decision.
* NEW (P0, needs a pre-registration; inference only, ≈ 1 h GPU): **X2b, GPT-2 splicing under the M6 protocol.**
  Same 512 + 64 Pile validation documents (`sample_manifest.csv`), 1024-token windows, document bootstrap, same
  controls; GPT-2 at depth-matched sites (Gemma `resid_post` 5/12/19 = `resid_pre` 6/13/20 of 26 → relative depth
  0.23/0.50/0.77 → GPT-2 `resid_pre` 3/6/9), with both the public res-jb SAEs (public-vs-public pairing with
  Gemma Scope) and the in-house R2 SAEs where they exist.
* NEW (P1): **X2c, sparsity normalisation for cross-model tables.** Report L0, L0/d_model and width/d_model per cell
  (Gemma 16k/2304 ≈ 7.1×, L0 ≈ 70–85; GPT-2 baseline 3072/768 = 4×, L0 128; R2 16×; res-jb 32×).
* NEW (P1): **X2d, Gemma representation preservation (M1/M2 + GoT cities frozen probes on Gemma Scope splices).**
  Without it the representation cell of the cross-model table stays EMPTY.
* NEW (P1): **X2e, steering parity.** Either run the Gemma steering protocol (`scripts/gemma/01_steering_sweep.py`:
  GoT cities, grouped splits, bare + context directions, norm-matched random controls) on GPT-2, or re-run Gemma at
  200 controls (C7/M4) *and* GPT-2 at the same count; otherwise steering stays model-specific (appendix).
* Causal (C1-style patching) and architecture comparisons stay **missing for Gemma** and must be shown as missing cells.
* **Superseded the same day** by the full audit `docs/2026-11-21_final_week_technical_audit.md` (task IDs XB, XT-G0,
  XT-G, DX, XC-1…XC-4, TI-1…TI-4, TI-G, XG-IH, XJ, XF). All PLANNED, awaiting the user's approval. Teammate evidence
  found: M6 (`main`), R3 (PR #30), `dhruv-causal` (unmerged, no PR: GPT-2 GoT causal test, SAE-in-the-loop on old
  prompts, frozen-probe decomposition).

## 2026-11-21 (final-week execution; plan approved)
* DONE: Phase 1 = audit, cross-model infrastructure, all gates, XT-G0 (Gemma task activations + K1/K7) (§55, D47).
* DONE: TI-1 TSP generalisation: GENERALISES, 3/3 cells SUPPORTED, cost guard met (§56, D48).
* DONE: X0 (§57) and SIL / XC-4 GPT-2 part (§58, D49). Gemma SIL not started (needs XC-1 site sweep first).
* DONE: XB primary arm (§59, D50): Gemma H1 64/64; GPT-2 128-token SAEs break down on long spans; no matched stratum. Context-controlled comparison = A4.
* DONE: XB A4 (128-token arm; §61, D52): GPT-2 back in distribution; most cross-model differences shrink; Holm p-floor disclosed.
* DONE: XT-G/DX (§63, D54): no readout shift; persona loss in both models (not honesty-specific); error concentrated along the task direction (truth for GoT, persona / neutral for RepE).
* PLANNED (approved, in order): batch-2 ladder (16k downloaded; 65k waits for disk), TI-2, TI-3, TI-4, XC-1…XC-3,
  XC-4/SIL, TI-G, X0, E1, PCA-CM-T, XG-IH / XJ (feasibility), XF.
* BLOCKED (disk): 65k downloads, TI-2/TI-4/TI-G/XG-IH training until the EBS increase (requested by the user) or
  measured free space allows; disk guard active.
* NEW (P1): cross-model truth claims must avoid ceiling tasks (Gemma GoT cities AUROC 1.000 at L12).

## 2026-11-21 additions (PR #31 merged with `origin/main` after PR #35 and PR #36)

* DONE (merge only; no experiment run): `origin/main` merged into `simba-paper-manuscript`. The restructured
  manuscript is kept; the nine legacy section files that PR #35 edited stay deleted, because their H1-TEST,
  AUDIT-SENS and TSP content is already in the new sections (checked claim by claim). `main.pdf` rebuilt.
* SUPERSEDES the 2026-11-17 merge-order line: #35 merged first, so the H1-TEST, AUDIT-SENS and TSP result folders
  the paper cites are now on `main`.
* DONE: Table `tab:evidence` no longer marks those three folders with the "not yet on `main`" dagger; R3 stays
  on PR #30 and keeps its dagger until #30 merges.
* OPEN: final R3 integration into the manuscript after PR #30 merges (D46 / §54 / results summary §27 reserved).

* DONE 2026-11-22: E1 task-level matched TopK: NOT robust, 1/4 differences persist (§62, D53).

## 2026-11-23 (recovery; final day)
* DONE: recovery (897/897 checkpoints verified); TI-2 analysis (NO TRANSFER DETECTED, VALIDATION); TI-4 review
  (COMBINES, VALIDATION).
* WITHDRAWN: TI-3 (pre-registered schedule rule; not to be re-run).
* PARTIAL: ladder batch 2.
  * Done: XB L12, 16 SAEs.
  * Missing: the XT-G `gemma_b2` arm (needs the 9.6 GB re-download) and the batch-2 analysis. Optional.
* IN PROGRESS: XC-3 steering parity; XC-2 Gemma GoT causal (both pre-registered today).
* DEFERRED (user, 2026-11-23): XC-1 (Gemma site sweep + M4; a like-for-like port is about 60 GPU h, so a reduced grid
  is needed), XF (fresh geonames TEST), M4 on Gemma. Re-approved by the user on 2026-11-23, in the order XF, then
  XC-1, then M4:
  * XF: **COMPLETED** 2026-11-23. P1 LOSS at 4/4 informative cells; P2 TSP FAILS TO REPLICATE (0/4).
  * XC-1: **COMPLETED** 2026-11-23 (validation). L0 slot and L23 final confirmed; M4 on Gemma justified.
  * M4-G: **COMPLETED** 2026-11-23 (validation). Preservation 0.96 / 0.75 / 0.70 at L0 slot / L12 final / L23 final;
    H4a and H4b met at 3/3. H4c (feature patches) not run; a possible follow-up.
* OPTIONAL, not scheduled: TI-G, ladder completion. DROPPED from priority: XG-IH, XJ.
* LOST: the TI-2 / TI-4 checkpoints (instance storage). Retraining is possible (about 3.7 GB, about 5.6 h) but not
  planned.
* OPEN: integrate `sae-research` with the `final-week/p*` PR stack (needs the user's approval; no merge or rebase done).

* DONE (2026-11-23 15:27 UTC): XC-3 steering parity.
  * H1/H2 met at 5/6 cells (not at Gemma L5).
  * H3 INCONCLUSIVE everywhere: retention CIs too wide with 86 statements.
  * NEW (optional): a larger RepE-LM TEST would be needed to resolve retention (H3).

* DONE (2026-11-23 16:40 UTC): XC-2 Gemma GoT causal.
  * T1 (mass-mean) and T2 (reconstruction) met at all 4 layers; the positive control has full power.
  * The cross-model contrast with the GPT-2 null is descriptive only.
  * NEW (optional): a matched cross-model causal test, i.e. the same SAE family type and joint strength selection.

## 2026-11-26 additions (PR #53 prepared for integration)
* DONE (infrastructure; no experiment run): D55 heading for the gzipped-outputs note; preflight
  `scripts/shared/compressed_outputs_preflight.py` and its tests; decompressed copies git-ignored (§64).
* OPEN (needs the user's approval): merge #53 into `main`, then update #41 (`final-week/p14-xb-a4-results`).
* DONE on the prepared #41 update (not pushed): #53 merged in with both sides' documentation kept; the two A4
  decompressed paths git-ignored; A4 README gives the preflight command for `07`.
* ~~OPEN: D/§ numbering of the open PR stack collides (#41, #42 and #43 each add D52 / §61); D55 / §64 are outside
  that range. A renumbering pass is needed before the stack merges.~~ **CORRECTED 2026-11-26:** there is no collision.
  The stacked PRs use D52/§61 (#41), D53/§62 (#42), D54/§63 (#43) in sequence; the earlier line compared each stacked
  PR with `main` cumulatively. Stack B (#47–#52) entries are unnumbered by design. No renumbering is needed.
* DONE on the integration line (not pushed): C4 (GPT-2 GoT causal test, Dhruv Rai) selectively extracted from
  `dhruv-causal` (D56, §65). OPEN: it needs its own PR into `main` (new branch, needs the user's approval) with
  Dhruv's review.

## 2026-11-26 integration line (prepared locally; nothing pushed or merged)
* DONE (verified; CI green at every step): #53 → #41 → #42 (E1) → #43 (XT-G) → #47 (recovery) → #48 (XC-3) →
  #49 (XC-2) → #50 (XF, with the XC-1/M4-G pre-registration, plus XF Option B) → #51 (XC-1) → #52 (M4-G) →
  manifest-helper fix → C4 (D56) → status corrections (D57). #46 (R3 evidence row) is handled as its own PR. See §66.
* OPEN (needs the user's approval, and one teammate review per PR under `protect_main`): merge order on GitHub is
  fixed by the stacks: #53, #41, #42, #43; then #47, #48, #49, #50, #51, #52; #46 independent. Each PR branch is
  updated by a fast-forward push of its integration commit.
* OPEN (needs a new branch, i.e. the user's approval): a PR for C4 + the manifest-helper fix, with Dhruv's review.
* DONE (user decision, D57): XF data stored as GeoNames ids with a deterministic, hash-checked rebuild (Option B).
* NOT IN THE NARRATIVE: TI-2 and TI-4 (provenance-limited, D57).


## 2026-11-28 (manuscript)
* DONE: 45-page manuscript recovered and verified; figure script recreated; formatting fixes; Review #10 audit.
* IN PROGRESS: Neural Networks restructuring (journal figure set written, unchecked; text not restructured). Next
  steps in `docs/RESEARCH_PROGRESS.md` §68.
* PENDING (authors): title, highlights, declarations, checkpoint archive (`research_paper/AUTHOR_CHECKLIST.md`);
  Review #10 team actions (`docs/REVIEW10_AUDIT.md`); remove the old 39-page section files after PR #61 is merged or closed.

## 2026-11-29 (manuscript)
* DONE (uncommitted, awaiting review): journal figure set checked and fixed; `main.tex` on the journal set; Tables 3, 4,
  6, 7 in the appendices; Section 5 tightened; "re-fitted" throughout; clean build (46 pages; main article 26). See
  `docs/RESEARCH_PROGRESS.md` §69.
* OPEN: verify Neural Networks abstract and highlight limits (Gemma figure redraw done in the final pass below).
* PENDING (authors): unchanged from 2026-11-28.
* DONE (2026-11-29, final pass, uncommitted): Gemma figures redrawn for print (7 pt); duplication check. Remaining open:
  Neural Networks abstract and highlight limits; author items; merge of `origin/main` (changelog conflict) and PR #61.
* DONE (2026-11-29, publication cleanup, uncommitted): Figs. 2, 3, 5, 7 redrawn; spelling; Tables 1, 2, J.32; landscape
  F.17-F.18; bibliography formatting; appendix float placement; AI-declaration wording (`docs/RESEARCH_PROGRESS.md` §70).

## 2026-12-01 (final report)
* DRAFT COMPLETE — committed as efd131a, pushed to report/final-capstone-report, and submitted for independent team
  review in PR #65. Awaiting peer review, CI validation and merge into main. F1 final capstone report in
  `reports/Latex_report/` (103 pages after the presentation cleanup; every experiment with its evidence label; claims
  ledger and citation checks). See `docs/RESEARCH_PROGRESS.md` §72.
* NEXT: independent team review of PR #65; CI validation; team confirmation of the individual contribution statements;
  instructor confirmation of the R4 layer-8 figure (committed 17.4 % / 17.0 % vs suggested 17.7 %); merge into `main`
  after approval; submission by 2026-12-05.
* OPEN (journal manuscript, not touched by the report task): carry the report's corrections into `research_paper/`
  if the authors agree (R5 caption, bootstrap floor, pooling example, necessity wording, label-alignment wording,
  error-term AUROC range, S5 ranges, learning-rate schedule).
* PROPOSED (not run): behavioural covariance-matched and shuffled-error controls; re-fit-under-noise reference;
  higher-resolution bootstrap re-analysis of XB/A4 (post hoc); depth x position design; public checkpoint archive.

## 2026-12-01 (journal manuscript revision, Professor Jafari's review)
* DONE locally (uncommitted): manuscript revision for items A–L, language, provisional four-author title page,
  finding-to-evidence table, claims ledger (79/79), post hoc 200,000-resample bootstrap (exploratory), submission
  documents in `research_paper/submission/`. See `docs/RESEARCH_PROGRESS.md` §73.
* NEXT: author review on 2026-12-02 (Professor Jafari, Aditi Shukla, Dhruv Rai); approval by all four authors;
  instructor confirmation of R4 17.4 %; browser check of the Neural Networks Guide for Authors; checkpoint archive
  decision; user commit/merge; submission by the corresponding author (F3; evidence due 2026-12-08).
* PROPOSED (not run): behavioural covariance-matched and shuffled-error controls; variance-matched enrichment reference;
  re-fit-under-noise reader; depth × token-position causal design; post hoc re-analysis of the A4 context-change
  comparison (324 rows); public checkpoint archive (`research_paper/submission/CHECKPOINT_ARCHIVAL_PLAN.md`).

## 2026-12-01 (closeout)
* DONE locally: R4 percentage numerically resolved (instructor confirmation pending); checkpoint inventory and archive
  package documents (`research_paper/archive/`); proofreading. See `docs/RESEARCH_PROGRESS.md` §74.
* NEXT (archive, F3): Aditi's read-only AWS/EBS access check; Dhruv: Kaggle rebuild location; author approval of
  release, licence and creators; package + verify + Zenodo sandbox + draft + publish + download-verify; then the
  post-publication data statement in the manuscript.

## 2026-12-04 (checkpoint release)
* DONE: checkpoint archive prepared (`docs/checkpoint_release/`). 11 licence-cleared archives (512 checkpoints, 19.59 GB)
  verified after a private upload (512/512 SHA-256); teammates download them onto the Capstone instance with a private link script.
* NEXT (team): Zenodo draft upload with `docs/checkpoint_release/zenodo_upload.sh`; agree on metadata and authors; publish;
  add the DOI to the paper (`research_paper/AUTHOR_CHECKLIST.md` item 9) and to `docs/checkpoint_release/README.md`.
* BLOCKED (permissions): 385 held-back checkpoints. Geometry-of-Truth fine-tunes (357): upstream dataset unlicensed,
  permission requested. RepE fine-tunes (28): upstream MIT, authors to confirm. See `docs/checkpoint_release/LICENSING.md`.

## 2026-12-04 (checkpoint availability)
* DONE locally: manuscript availability statement updated from PR #67 (512 cleared and staged, 385 withheld, no DOI).
* NEXT: review and merge PR #67; Zenodo metadata approval by all four authors; publish the 512; Geometry of Truth
  permission and RepE agreement for the 385; post-publication statement with the verified DOI.

## 2026-12-05 (Neural Networks compliance)
* DONE locally on `paper/neural-networks-submission-prep`: abstract, cross-references, appendix numbering, APA 7
  references, publication figures, declarations, submission documents and the draft package. See §76.
* NEXT (F3): author approvals; Elsevier declarations-tool document; corresponding-author contact details; compute
  disclosure; two reference decisions; Editorial Manager biber check; Zenodo DOI; then submission by the corresponding
  author.

## 2026-12-05 (presentation deliverable: Splice Lab demo, branch `demo/splice-lab`)
* DONE (2026-12-07, branch `deploy/modal` from c1157ca, local commits only): public deployment on Modal at
  https://aditi650--sae-faithfulness-demo.us-east.modal.run. It supersedes the Tailscale Funnel link (§83).
  * Parity with EC2: 16/16 requests within 1e-5, max abs diff 2.0e-6.
  * Browser test on the public URL: 32/32.
  * The GPU scales to zero.
  * Cost: at most $20/month above the $30 credit.

  See `splice_lab/deploy/modal/`. Branch pushed and PR opened into `main` (user-approved); NOT merged. OPEN: user
  review and merge decision.
* DONE (2026-12-05; all phases 0–7 complete, see `splice_lab/PROGRESS.md`). Optional follow-ups: rehearse the
  presentation through the laptop SSH tunnel; decide whether to merge `demo/splice-lab` (needs the user's approval).
* DONE (2026-12-06, branch `demo/paragraph-gen` from 683b1db, local commits only): paragraph generation in the
  playground (greedy, 64/128/256 new tokens, SAE spliced at every non-BOS position with KV cache, streamed;
  free-running vs teacher-forced metrics kept apart; both models live; recorded fallback). Gates G1–G8 before the
  frontend. Also carries the startup fix (no predictions while a model is loading; request timeouts). Plan:
  `splice_lab/PROGRESS.md`, "Paragraph generation". Gates G1–G8 passed (run 2; Deviation 1); browser 29/29.
  OPEN: user review; push or merge only with approval. NOT STARTED (by request): causal steering in the playground.
* DONE (2026-12-07, branch `demo/paragraph-gen`, local commits only): decoding study for paragraph generation
  (pre-registered plan, gates R0-R6 against Hugging Face, 7 configurations × 8 prompts × 3 seeds × 2 models). Default
  sampled preset top-p 0.9 / temperature 0.7 by the pre-registered rule; Greedy kept. Greedy / Sampled + seed control
  in the page; browser 32/32. OPEN (optional): stronger coupling of the streams' random numbers (e.g. shared Gumbel
  noise) so sampled SAE paragraphs stay with the original longer.
* DONE (2026-12-06, local commits only): three-architecture playground (ReLU / TopK / JumpReLU panels; GPT-2 L8
  matched-L0 checkpoints; Gemma JumpReLU only, the others not available). Gates L1–L8 passed. OPEN: user review; push
  or merge only with approval. Supersedes the next item.
* OPEN (optional, needs a decision): Gemma-2-2B has no ReLU or TopK SAE in this project. Comparing all three on Gemma
  would need in-house training at layer 12 at matched L0 (a new pre-registered experiment), or a vetted public release.
* SUPERSEDED (2026-12-06): live interactive playground (any prompt, GPT-2 and Gemma, without vs with
  SAE, per-input metrics). Gates L1–L8 passed; Gemma served in float32. See `splice_lab/PROGRESS.md`, "Live
  playground". OPEN: user review; push or merge of `demo/splice-lab` only with approval. Supersedes the next item.
* SUPERSEDED (2026-12-06): two-model interactive demo (GPT-2 / Gemma, without vs with SAE, verified
  precomputed next-token examples, Gemma reproduction gate against M6 and fp32). See `splice_lab/PROGRESS.md`,
  "Two-model demo". OPEN: user review; push or merge of `demo/splice-lab` only with approval. Supersedes the next item.
* SUPERSEDED (2026-12-06): simplify the Splice Lab into a plain research website.
  * Replace live inference with verified precomputed next-token examples, independently recomputed.
  * Use the original draw.io diagram.
  * Plan: `splice_lab/PROGRESS.md`, "Simplification".
* IN PROGRESS (2026-12-07): public link for the playground. Done: public mode, systemd service, branch pushed,
  `demo/splice-lab` archived as a tag. Open:
  * the user installs Tailscale and runs `tailscale up`;
  * `tailscale funnel --bg 8000`;
  * an external test;
  * a later decision on deleting `demo/splice-lab` and closing PR #70.
  See `splice_lab/PROGRESS.md`, "Public link".
* SUPERSEDED (2026-12-07, by the systemd service `splice-lab`): add the `@reboot` crontab entry for `splice_lab/scripts/start_tmux.sh`. Without it the demo must be
  started by hand after every instance reboot or stop/start. Command: `splice_lab/README.md`, "Start automatically after
  a reboot".
* (approved 2026-12-05): live GPT-2 splicing demo (FastAPI backend reusing `Splicer`/`owt_eval`/
  `noise_like_error`/`load_sae`), verification gate against Phase 0 / ladder / IMP-L results, presentation frontend
  (layers L1/L3/L8/L11; Gemma precomputed only) and a research-explanation PDF. Plan:
  `docs/2026-12-05_DEMO_FRONTEND_BACKEND_PDF_PLAN.md`. Phase-by-phase status, decisions and resume notes:
  `splice_lab/PROGRESS.md` (single tracker for this deliverable). No new research experiment; validation rows only.
