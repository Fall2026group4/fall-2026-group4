# Final report figures

All figures are vector PDFs.

## `ms/`: copied unchanged

| File | Source | SHA-256 (first 16) |
|---|---|---|
| fig_framework.pdf, fig_methods.pdf, fig_reconstruction_behaviour.pdf, fig_m2_information.pdf, fig_causal.pdf, fig_scaling.pdf, fig_crossmodel.pdf, fig_rlm_layers.pdf, fig_impl_multilayer.pdf, fig_e3_preservation.pdf | `research_paper/Latex_Fig_journal/` at `ff83215` (built by `scripts/shared/build_final_paper_figures.py --set journal`) | 7a276a908663a2e7 (framework), e18f54e280d3a73b (methods), 7b48bae5c52c032f (reconstruction_behaviour), bea3661492708418 (m2_information), 3e73fa5765187c67 (causal), 869b415e7c32899b (scaling), f2b12e25304de39d (crossmodel), 9425fdbd71e55edd (rlm_layers), a588280f0cd32617 (impl_multilayer), 101f181f3d75c79c (e3_preservation) |
| fig2_splicing_by_layer.pdf, fig3_h_g1_paired_difference.pdf | `research_paper/Latex_Fig_journal/gemma/` | 36b60e272cbc283a, 08d5052adf9c736d |
| gemma_fig4_source_variation.pdf | `research_paper/figures_regenerated/gemma/fig4_source_variation.pdf` | 05d7f425a7c309f4 |
| owt_all_layers_actual_l0.pdf | `results/openwebtext/figures/vector/all_layers_actual_l0.pdf` | 49dbaaa7e8e1df62 |
| hist6c_causal_vs_200_controls.pdf | `results/repe/steering/causal_random_controls/figures/vector/causal_vs_200_gaussian_controls.pdf` | c4c48f118aa9db06 |
| x0_exposure_curve.pdf | `results/openwebtext/r2_scaled_saes/scaling/figures/x0_exposure_curve.pdf` | c864dbd39934bc76 |

## `gen/`: generated for this report

Built from committed result files only, by `scripts/build_report_artifacts.py` (figures and the tables in
`tables/gen/`) and `scripts/build_architecture_pdf.py` (`fig_architecture.pdf`, a print rendering of the element list in
`architecture/diagrams/build_sae_architecture.py`). `gen/MANIFEST.csv` lists every output with the SHA-256 prefix of each
input file. Re-run from the repository root with `--overwrite` to rebuild; the scripts refuse to overwrite otherwise.

| File | Content | Inputs |
|---|---|---|
| fig_sites_confound.pdf | M3 and XC-1 site sweeps with M4 / M4-G preservation (depth--position confound) | `results/repe/causal_site_sweep/`, `results/cross_model/xc1_gemma_site_sweep/`, M4, M4-G |
| fig_xb_context.pdf | Gemma damage ratio at 1,024 vs 128 tokens | `results/cross_model/xb_matched_splicing/` |
| fig_truth_steering.pdf | C4 and XC-2 truth-direction effects | `results/geometry_of_truth/causal_truth_steering/`, `results/cross_model/xc2_gemma_got_causal/` |
| fig_xc3.pdf | XC-3 steering retention | `results/cross_model/xc3_steering_parity/test/` |
| fig_sil.pdf | SIL retention by splice depth | `results/repe/sae_in_the_loop_mediation/validation/` |
| fig_r3.pdf | R3 splice damage vs L0 by width | `results/gemma2_pile/r3_gemma_scope_ladder/ladder/` |
| fig_gemma_steering.pdf | Gemma layer-11 steering sweep | `results/gemma/steering_sweep_layer11/` |
| fig_eda_pile.pdf | Pile EDA: sources and truncation | `results/gemma2_pile/pile_*.csv` |
| fig_architecture.pdf | System architecture (print colours) | `architecture/diagrams/build_sae_architecture.py` |

Colours follow a fixed categorical order (blue, orange, aqua, yellow, magenta, green) with marker shapes as a second
encoding for print.
