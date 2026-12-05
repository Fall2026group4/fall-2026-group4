# Model cards (draft)

Common to all in-house SAEs: base model GPT-2 Small (12 blocks, residual width 768); hook
`blocks.{L}.hook_resid_pre` (TransformerLens); beginning-of-sequence position excluded from training; trained on
OpenWebText activations at 128-token contexts (they degrade on longer contexts, see manuscript Appendix H). Intended use:
research on SAE faithfulness and reproduction of the manuscript. Not intended for production or safety-critical use.
Checkpoints are PyTorch files loaded with `torch.load(..., weights_only=False)`; verify hashes first.

## Base SAEs (`owt_uninterrupted`, Tier 1, 108 files, 2.04 GB)
ReLU, TopK (k = 128) and JumpReLU (sigmoid straight-through surrogate, τ = 0.1); 3,072 latents; target L0 128 via a
multiplicative sparsity controller (TopK fixed); layers 0–11; seeds 42, 1042, 2042; 15,000 Adam steps (lr 3 × 10⁻⁴,
batch 256 with replacement, clip 10) over 101,600 unique OWT tokens (~38 passes); decoder columns renormalised every step.
**Limitations:** not converged; layer-0 JumpReLU seed 42 is sparsity-unmatched (L0 74.6) and excluded from rankings;
JumpReLU and TopK have many dead latents at early layers (worst run ~95.7 %). Loader:
`src.evaluation.faithfulness_metrics.load_sae`. Evidence: OWT reconstruction table (test), Findings 1–3.

## Data-scaled SAEs (`owt_r2_scaled`, Tier 1, 39 files, 2.44 GB)
Layers 1, 8, 11; TopK with auxiliary dead-latent loss, BatchTopK, ReLU controlled to L0 128, each 12,288 latents, seeds
42/1042/2042; TopK width ablation at 3,072; one TopK frozen-random-decoder baseline per layer. ~100M unique OWT tokens,
one pass; Adam lr 2 × 10⁻⁴, batch 4,096 tokens, 500-step linear warm-up, linear decay over the last 20 %, clip 1.0;
encoder initialised to the decoder transpose. Loader: `src.sae.modern_sae.build_from_checkpoint`. Evidence: M5
(confirmed test for reconstruction and behaviour). Intermediate 10M/25M/50M checkpoints: `owt_r2_scaled_intermediate`
(Tier 2, 117 files, 7.31 GB).

## Behaviour-targeted fine-tunes (`owt_r4_kl_finetune`, Tier 1, 12 files, 0.91 GB)
R2 TopK at layers 8 and 11, 5M OWT tokens, lr 2 × 10⁻⁵, NMSE + α·KL(p‖p̂) (`kl` arm) or NMSE only (`mse` control),
seeds 42/1042/2042; L0 fixed at 128.

## Truth-focused fine-tunes (`got_multilayer_finetune`, Tier 1, 81 files, 1.53 GB)
Base SAEs at layers 3, 8, 9; OWT-only, Method A (GoT city group A + OWT replay) and output-KL arms; 500 steps, lr 10⁻⁵.
Output-KL ReLU/JumpReLU at layers 8–9 violate the L0 guard (not creditable). Trained on Geometry of Truth statements.

## Truth-subspace penalty fine-tunes (`got_tspr_replication`, Tier 1, 120 files, 9.07 GB; base seeds `owt_r2_tspr_base`, 5 files)
R2 TopK layer 8; 8 seeds × {control, TSP, random, PCA, shuffled subspace} × 3 cross-fitted city folds; L0 128. In
distribution only: did not replicate on fresh cities (XF). TI-1 extension to other cells: `ti1_tsp_generalisation`
(Tier 2, 81 files, 6.12 GB, registry status UNREVIEWED).

## Task-L0-matched TopK (`e1_task_l0_matched_topk`, Tier 2, 36 files, 0.68 GB; registry status UNREVIEWED)
TopK trained at the task-level L0 of each competitor; supports the architecture caveat (Appendix C).

## Tier 2 legacy and Tier 3
1,000-step sweep (108), layer-6 resume base SAEs (12) and 16 historical, pilot, smoke and superseded families: see
`EXPERIMENT_CHECKPOINT_MAPPING.csv`. They are not manuscript evidence except where the mapping says so.
