# Archive descriptions (this share)

This share contains **11 archives, 512 checkpoints, 19.59 GB**. All are GPT-2 small residual-stream SAEs trained on OpenWebText only.
Paths inside each archive match `checkpoint_registry.csv`. Per-file details are in `MANIFEST_shared.csv`.

## `gpt2-small_openwebtext_convergence_part1of2.tar`
Base SAEs trained on OpenWebText activations with convergence checkpoints; includes the AUTHORITATIVE single uninterrupted 15k-step runs (all 12 layers) and superseded warm-start runs.

* 126 checkpoints, 3.74 GB; SHA-256 `efb5efb5864eed5408e444fce2d337666bb98614d0633436bd0544a205dba9b7`
* status: AUTHORITATIVE ×72, PILOT ×18, SUPERSEDED ×36
* architecture: jumprelu ×42, relu ×42, topk ×42; latents: 3072 ×126; layers: [0, 1, 2, 3, 4, 5, 10, 11]
* families: owt_p1_pilot, owt_uninterrupted, owt_warmstart

## `gpt2-small_openwebtext_convergence_part2of2.tar`
Base SAEs trained on OpenWebText activations with convergence checkpoints; includes the AUTHORITATIVE single uninterrupted 15k-step runs (all 12 layers) and superseded warm-start runs.

* 63 checkpoints, 1.98 GB; SHA-256 `63fee07735bfe26177c1d71d5753887952ba0de87a86ebfaffb7522049c31208`
* status: AUTHORITATIVE ×36, EXPLORATORY ×3, PILOT ×6, VALID_SCOPE ×18
* architecture: jumprelu ×23, relu ×20, topk ×20; latents: 3072 ×63; layers: [6, 7, 8, 9]
* families: owt_convergence_initial, owt_kernel_ste, owt_p1_pilot, owt_resume_layer6, owt_uninterrupted

## `gpt2-small_openwebtext_e1_task_matched_topk.tar`
E1: TopK SAEs whose target L0 is matched per task (UNREVIEWED).

* 36 checkpoints, 0.68 GB; SHA-256 `c4806e70628ec2d02606bf2369274cbb5bb15dcaeaefde08dc1a3a045227be31`
* status: UNREVIEWED ×36
* architecture: topk ×36; latents: 3072 ×36; layers: [1, 8, 11]
* families: e1_task_l0_matched_topk

## `gpt2-small_openwebtext_r2_scaled_saes_part1of3.tar`
R2 data-scaled SAEs (100M OpenWebText tokens, 12288 latents, modern_v1) at layers 1, 8, 11; final checkpoints are AUTHORITATIVE, 10M/25M/50M-token intermediates VALID_SCOPE.

* 52 checkpoints, 3.25 GB; SHA-256 `9c7aac04127dafee9376e0ec633af7405319ffabb2aa3f4bb09cc90c2780f702`
* status: AUTHORITATIVE ×13, VALID_SCOPE ×39
* architecture: batchtopk ×12, relu ×12, topk ×24, topk_frozen_decoder ×4; latents: 12288 ×40, 3072 ×12; layers: [1]
* families: owt_r2_scaled, owt_r2_scaled_intermediate

## `gpt2-small_openwebtext_r2_scaled_saes_part2of3.tar`
R2 data-scaled SAEs (100M OpenWebText tokens, 12288 latents, modern_v1) at layers 1, 8, 11; final checkpoints are AUTHORITATIVE, 10M/25M/50M-token intermediates VALID_SCOPE.

* 52 checkpoints, 3.25 GB; SHA-256 `401cfb5f5dc3ef9fdb9fbeae536d6e68cbc38e26fc87baeaddfe93364c1a8201`
* status: AUTHORITATIVE ×13, VALID_SCOPE ×39
* architecture: batchtopk ×12, relu ×12, topk ×24, topk_frozen_decoder ×4; latents: 12288 ×40, 3072 ×12; layers: [11]
* families: owt_r2_scaled, owt_r2_scaled_intermediate

## `gpt2-small_openwebtext_r2_scaled_saes_part3of3.tar`
R2 data-scaled SAEs (100M OpenWebText tokens, 12288 latents, modern_v1) at layers 1, 8, 11; final checkpoints are AUTHORITATIVE, 10M/25M/50M-token intermediates VALID_SCOPE.

* 52 checkpoints, 3.25 GB; SHA-256 `6ca8e1765fa09181857e734aa931722056f1cdb625656a624e6b479ff5c65b25`
* status: AUTHORITATIVE ×13, VALID_SCOPE ×39
* architecture: batchtopk ×12, relu ×12, topk ×24, topk_frozen_decoder ×4; latents: 12288 ×40, 3072 ×12; layers: [8]
* families: owt_r2_scaled, owt_r2_scaled_intermediate

## `gpt2-small_openwebtext_r2_tspr_base_seeds.tar`
Extra R2 TopK layer-8 base SAEs (seeds 3042-7042) trained with the same recipe.

* 5 checkpoints, 0.38 GB; SHA-256 `f22157b2c382fa3a916ccdec31a3a67f0bcc417b963224117a9e4a7fddf16992`
* status: VALID_SCOPE ×5
* architecture: topk ×5; latents: 12288 ×5; layers: [8]
* families: owt_r2_tspr_base

## `gpt2-small_openwebtext_r4_kl_finetune.tar`
R4: KL / MSE-control fine-tunes of R2 TopK SAEs at layers 8 and 11.

* 12 checkpoints, 0.91 GB; SHA-256 `f4331a3a62d418b10655a2ee75d99f40dbcc99c3933cab77a6a678c06753cc9a`
* status: VALID_SCOPE ×12
* architecture: topk ×12; latents: 12288 ×12; layers: [8, 11]
* families: owt_r4_kl_finetune

## `gpt2-small_openwebtext_reconstruction_evaluation.tar`
Pipeline smoke-test checkpoints (SMOKE, never a result).

* 3 checkpoints, 0.06 GB; SHA-256 `37688b41855d9de5874b3bde89eb7682466d7b904a14baa4cf0ae555493b1a3a`
* status: SMOKE ×3
* architecture: jumprelu ×1, relu ×1, topk ×1; latents: 3072 ×3; layers: [6]
* families: smoke

## `gpt2-small_openwebtext_sae_pilot.tar`
The first 1000-step pilot SAEs (HISTORICAL; load with trusted=True).

* 3 checkpoints, 0.06 GB; SHA-256 `416e45bd53a119d3da3955b84af1cb3982f285105f96c6d62e4c079fc02844b1`
* status: HISTORICAL ×3
* architecture: jumprelu ×1, relu ×1, topk ×1; latents: 3072 ×3; layers: [6]
* families: owt_pilot

## `gpt2-small_openwebtext_sae_sparsity_sweep.tar`
1000-step sparsity sweep across layers and architectures; for convergence-speed comparisons only.

* 108 checkpoints, 2.04 GB; SHA-256 `b145014d41806df9405cf37b4176caab30fb5b2d1d87f431db94547a49fc4b35`
* status: VALID_SCOPE ×108
* architecture: jumprelu ×36, relu ×36, topk ×36; latents: 3072 ×108; layers: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
* families: owt_sweep_1000

## Held back (not in this share)
10 archives (385 checkpoints, 19.63 GB) of SAEs fine-tuned on Geometry-of-Truth or RepE statements are held back while the authors settle redistribution. They are listed in the registry and checksum files:

* `gpt2-small_geometry_of_truth_sae_finetuning.tar`
* `gpt2-small_geometry_of_truth_truth_subspace_preservation_part1of5.tar`
* `gpt2-small_geometry_of_truth_truth_subspace_preservation_part2of5.tar`
* `gpt2-small_geometry_of_truth_truth_subspace_preservation_part3of5.tar`
* `gpt2-small_geometry_of_truth_truth_subspace_preservation_part4of5.tar`
* `gpt2-small_geometry_of_truth_truth_subspace_preservation_part5of5.tar`
* `gpt2-small_geometry_of_truth_tsp_generalisation_part1of3.tar`
* `gpt2-small_geometry_of_truth_tsp_generalisation_part2of3.tar`
* `gpt2-small_geometry_of_truth_tsp_generalisation_part3of3.tar`
* `gpt2-small_repe_sae_finetuning.tar`
