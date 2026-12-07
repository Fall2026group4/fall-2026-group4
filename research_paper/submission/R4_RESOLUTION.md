# R4 layer-8 behavioural improvement: 17.4 % vs the suggested 17.7 % (2026-12-01)

**Status: NUMERICALLY RESOLVED — INSTRUCTOR CONFIRMATION PENDING.** Professor Jafari has not yet confirmed this.

## Primary evidence

* Held-out (confirmatory test) values: `results/shared/m5_confirmatory_test/m5_rows.csv` (per seed, column
  `splice_delta_ce`) and `results/shared/m5_confirmatory_test/comparisons.csv` (rows K1 and K4, metric
  `splice_delta_ce`). Pre-registration: `results/shared/m5_confirmatory_test/preregistration.json`; R4 design:
  `results/openwebtext/r4_kl_finetune/preregistration.json`.
* Protocol formula: improvement = 100 × (mean of the three seed-paired differences) / (reference mean)
  (`scripts/openwebtext/19_r4_analysis.py:58`, used again for the M5 test pass). Because the mean of paired differences
  equals the difference of means, this is 100 × (reference mean − improved mean) / reference mean, the formula in
  `CLAUDE.md`.
* Layer-8 spliced ΔCE (nats per prediction), seeds 42 / 1042 / 2042:
  * KL fine-tune (R4): 0.0524348, 0.0522729, 0.0496228 → mean **0.0514435**
  * MSE-only control on identical tokens: 0.0634546, 0.0635221, 0.0598920 → mean **0.0622896**
  * scaled R2 TopK base: 0.0627131, 0.0629872, 0.0603195 → mean **0.0620067**

## Comparison

| Comparison | Reference | Improved | Formula | Result | Source | Status |
|---|---|---|---|---|---|---|
| K1: R4 vs MSE-only control, aggregate means (protocol) | 0.0622896 | 0.0514435 | 100 × (ref − new) / ref | **17.41 %** | M5 `comparisons.csv` (`improvement_pct` 17.412) | reported value; matched control on identical tokens isolates the KL term |
| K1, mean of per-seed percentages | per seed | per seed | mean of 17.37, 17.71, 17.15 | 17.41 % | M5 `m5_rows.csv` | same to two decimals |
| K4: R4 vs scaled base, aggregate means | 0.0620067 | 0.0514435 | as above | **17.04 %** | M5 `comparisons.csv` | secondary: confounds the KL term with 5M extra training tokens |
| K4, mean of per-seed percentages | per seed | per seed | mean of 16.39, 17.01, 17.73 | 17.04 % | M5 `m5_rows.csv` | — |
| Rounded values as printed in the earlier manuscript text | 0.062 | 0.051 | as above | **17.74 %** | manuscript §5.4 (before this change) | rounding artefact |
| Validation pass (not the reported split) | 0.0601 | 0.0493 | as above | 17.9 % | `results/openwebtext/r4_kl_finetune/README.md`; Appendix Table F (R4, labelled VALIDATION) | validation, superseded for the claim by the held-out test |

## Explanation

The manuscript printed the layer-8 means as 0.062 and 0.051. With those rounded numbers,
100 × (0.062 − 0.051) / 0.062 = 17.74 %, which matches 17.7 %. The unrounded means (0.0622896 and 0.0514435) give
17.41 %. Two single seeds also come close to 17.7 % (seed 1042 against the control, 17.71 %; seed 2042 against the base,
17.73 %), so a per-seed reading cannot be ruled out, but no aggregate calculation under either denominator gives
17.7 %. The R4 design names K1 (KL fine-tune vs the identical-token MSE-only control) as the primary behavioural
comparison and K4 (vs the base) as the net effect (`results/openwebtext/r4_kl_finetune/README.md`, lines 31 and 34), so
**17.4 %** is retained.

## Manuscript changes

§5.4 now prints the four-decimal means of Appendix Table F (0.0623 → 0.0514 at layer 8; 0.0964 → 0.0807 at layer 11) and
states that the percentages use the unrounded three-seed means. 17.4 % also appears in Table 2 and Appendix Table F;
17.9 % appears only in the validation Table R4. No other file (abstract, highlights, cover letter, discussion,
conclusion) quotes this percentage. The claims ledger checks the new numbers.

## Proposed reply to Professor Jafari

> Dear Professor Jafari,
>
> Thank you for checking the R4 layer-8 result. Your 17.7 % follows from the rounded values printed in the manuscript:
> 100 × (0.062 − 0.051) / 0.062 = 17.7 %. Our reported value uses the unrounded three-seed means from the held-out test
> pass: the identical-token MSE-only control has a spliced ΔCE of 0.06229 nats and the behaviour-targeted SAE 0.05144
> nats, so 100 × (0.06229 − 0.05144) / 0.06229 = 17.4 %. The control is the primary comparison in the R4 design, because
> it saw the same fine-tuning tokens and differs only in the KL term; against the original scaled base (the design's
> net-effect comparison) the improvement is 17.0 %.
> The mean of the per-seed percentages is also 17.4 %. To avoid the ambiguity, the revised manuscript now prints the
> four-decimal means (0.0623 → 0.0514) and states that the percentages use unrounded means. We have kept 17.4 % and would
> be grateful if you could confirm that this resolves the point.
