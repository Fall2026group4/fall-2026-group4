# Licensing status of all 897 checkpoints

Last checked 2026-12-04. **This is not legal advice.** The authors make the final decision; GW Libraries' scholarly
communication office can advise.

## Summary
| Group | Checkpoints | GB | Archives | Status |
|---|---|---|---|---|
| Trained on OpenWebText only | 512 | 19.59 | 11 | **Cleared: shared now and may go to Zenodo** |
| Fine-tuned on RepE honesty statements | 28 | 0.53 | 1 | **Held back:** upstream is MIT; the authors still have to agree to publish |
| Fine-tuned on Geometry-of-Truth statements | 357 | 19.10 | 9 | **Held back:** the upstream dataset has no licence; permission has been requested |

**Do not upload held-back archives to Zenodo, or share them outside the project team, until this file is updated
to say they are cleared.**

## Evidence
* **What the files contain (all 897 scanned):** SAE weights, configs, metrics, provenance strings and hashes, and
  optimizer/RNG state for 57 files. No dataset text, activations or rows are embedded. No third-party SAE weights are included. All are
  GPT-2 small SAEs (`d_in` 768); none derive from Gemma.
* **GPT-2 small** (all 897): OpenAI's modified MIT licence, which permits derivatives.
* **OpenWebText** (all 897; Skylion007/openwebtext): CC0-1.0 according to its dataset card.
* **RepE** (28): all 597 statements used (`data/repe/facts_clean.csv`) are in `data/facts/facts_true_false.csv`
  of andyzoujm/representation-engineering, which is MIT-licensed. The statements originally come from Azaria & Mitchell (2023).
  Publishing with the MIT notice and citations to Zou et al. (2023) and Azaria & Mitchell (2023) looks consistent with that licence.
* **Geometry-of-Truth** (357): fine-tuned on `cities` / `neg_cities` (every one of the 1,496 city names comes
  from the GeoNames export in the GoT repo; GeoNames data is CC BY 4.0) and on `larger_than` / `smaller_than` (synthetic
  number comparisons written by the GoT authors). The GoT families `companies`, `common_claim` and `counterfact` were used for
  **evaluation only**, which does not change weights. saprmarks/geometry-of-truth has **no licence** (GitHub API
  `license: null`). The weights contain no statements, and the underlying facts are not copyrightable in the US, but the
  compilation itself is unlicensed, and whether weights trained on it count as derivative works is unsettled.

## How held-back checkpoints may still be shared
1. With the upstream authors' permission (requested for GoT): then publish with citations.
2. Zenodo **restricted access**: the record is public, and the files are released on approved request.
3. Team-only private sharing for internal research. This is not publication.
4. Publishing the recipe (scripts, configs and registry SHA-256s) instead of the weights.

## Per family
| Family (`docs/checkpoint_registry.csv`) | Checkpoints | GB | Registry status counts | Licensing |
|---|---|---|---|---|
| `e1_task_l0_matched_topk` | 36 | 0.68 | UNREVIEWED 36 | CLEARED: shared now |
| `owt_convergence_initial` | 6 | 0.34 | VALID_SCOPE 6 | CLEARED: shared now |
| `owt_kernel_ste` | 3 | 0.17 | EXPLORATORY 3 | CLEARED: shared now |
| `owt_p1_pilot` | 24 | 0.45 | PILOT 24 | CLEARED: shared now |
| `owt_pilot` | 3 | 0.06 | HISTORICAL 3 | CLEARED: shared now |
| `owt_r2_scaled` | 39 | 2.44 | AUTHORITATIVE 39 | CLEARED: shared now |
| `owt_r2_scaled_intermediate` | 117 | 7.31 | VALID_SCOPE 117 | CLEARED: shared now |
| `owt_r2_tspr_base` | 5 | 0.38 | VALID_SCOPE 5 | CLEARED: shared now |
| `owt_r4_kl_finetune` | 12 | 0.91 | VALID_SCOPE 12 | CLEARED: shared now |
| `owt_resume_layer6` | 12 | 0.68 | VALID_SCOPE 12 | CLEARED: shared now |
| `owt_sweep_1000` | 108 | 2.04 | VALID_SCOPE 108 | CLEARED: shared now |
| `owt_uninterrupted` | 108 | 2.04 | AUTHORITATIVE 108 | CLEARED: shared now |
| `owt_warmstart` | 36 | 2.04 | SUPERSEDED 36 | CLEARED: shared now |
| `smoke` | 3 | 0.06 | SMOKE 3 | CLEARED: shared now |
| `got_e2e_inspired_layer6` | 18 | 0.34 | PILOT 18 | HELD BACK: Geometry-of-Truth (permission requested) |
| `got_finetuned` | 6 | 0.11 | VALID_SCOPE 6 | HELD BACK: Geometry-of-Truth (permission requested) |
| `got_kl_weight_ablation_layer6` | 6 | 0.11 | PILOT 6 | HELD BACK: Geometry-of-Truth (permission requested) |
| `got_method_a_layer6` | 16 | 0.30 | PILOT 16 | HELD BACK: Geometry-of-Truth (permission requested) |
| `got_multilayer_finetune` | 81 | 1.53 | PILOT 81 | HELD BACK: Geometry-of-Truth (permission requested) |
| `got_truth_aware_pilot` | 9 | 0.17 | PILOT 9 | HELD BACK: Geometry-of-Truth (permission requested) |
| `got_tsp_pilot` | 12 | 0.91 | PILOT 12 | HELD BACK: Geometry-of-Truth (permission requested) |
| `got_tspr_replication` | 120 | 9.07 | VALID_SCOPE 120 | HELD BACK: Geometry-of-Truth (permission requested) |
| `got_tspr_smoke` | 5 | 0.38 | SMOKE 5 | HELD BACK: Geometry-of-Truth (permission requested) |
| `method_a_repro_check` | 3 | 0.06 | SMOKE 3 | HELD BACK: Geometry-of-Truth (permission requested) |
| `ti1_tsp_generalisation` | 81 | 6.12 | UNREVIEWED 81 | HELD BACK: Geometry-of-Truth (permission requested) |
| `repe_r1_honesty_layer6` | 27 | 0.51 | PILOT 27 | HELD BACK: RepE (MIT upstream; authors to confirm) |
| `repe_r1_repro_check` | 1 | 0.02 | SMOKE 1 | HELD BACK: RepE (MIT upstream; authors to confirm) |
