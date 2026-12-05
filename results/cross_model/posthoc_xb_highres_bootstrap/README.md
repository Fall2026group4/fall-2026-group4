# Post-hoc higher-resolution bootstrap of XB_H1 (XB primary arm and A4 128-token arm) (2026-12-01). Status: COMPLETED (exploratory, post hoc)

Evidence level: **exploratory (post hoc sensitivity analysis)**. Not pre-registered. It changes no pre-registered
verdict or evidence label of XB or A4; those stay as frozen in `../xb_matched_splicing/analysis_v1/` and
`../xb_matched_splicing/a4_ctx128/analysis_a4/`.

Context: journal-manuscript revision requested by Professor Amir Hossein Jafari (review e-mail of 2026-12-01, item J). No model
was trained or run; the analysis re-uses committed per-document results only.

## 1. Before implementation

* **Research question:** Is the pre-registered XB_H1 Holm outcome for the GPT-2 families (0 of 159 cells Holm-supported in
  each of the four GPT-2 families) a consequence of the bootstrap's p-value resolution rather than of the data?
* **Hypothesis (descriptive):** With 1,000 resamples the smallest attainable p is 0.001 (`p = min(1, 2·min(tail) + 1/NB)`,
  `scripts/cross_model/03_matched_splicing_analysis.py:140`), so Holm over 159 cells cannot go below 0.159. With enough
  resamples the Holm-adjusted p-values become informative, and cells with uncorrected 95 % intervals far from zero are
  expected to pass Holm.
* **Why it is needed:** the manuscript reports the uncorrected interval verdicts as descriptive because the frozen Holm
  labels carry no evidential weight for the GPT-2 families. A higher-resolution re-analysis shows whether that
  limitation hides a different conclusion. It is a statistical-resolution check only; it bears on behavioural
  faithfulness (splicing), not on information or causal preservation.
* **Design:**
  * Inputs (committed, unchanged): `../xb_matched_splicing/runs/*/per_doc.csv[.gz]` and
    `../xb_matched_splicing/a4_ctx128/runs/*/per_doc.csv[.gz]`, restricted to the runs present in the frozen
    `h1_by_sae.csv` of each tree (the later `gemma_pile_shared_b2` run is not part of either frozen analysis).
    Compressed inputs are checked against the committed SHA-256 of their uncompressed content.
  * Statistic (identical to the frozen analysis): per document d = (CE_SAE − CE_random) / n_pred; the statistic is the
    mean of d over documents; resampling unit is the document; the same resample matrix is used for every SAE of a run
    (paired design, as in the frozen script).
  * Resamples: **NB = 200,000**, random seed **20261201** (`numpy.random.default_rng`, re-created per run as in the frozen
    script). Smallest attainable p = 1/200,000 = 5 × 10⁻⁶; Holm × 159 → 7.95 × 10⁻⁴, below 0.05.
  * p-value formula unchanged: `p = min(1, 2·min(P(d* ≤ 0), P(d* ≥ 0)) + 1/NB)`; 95 % percentile interval.
  * Multiplicity: Holm within (model, corpus, context), the frozen families (GPT-2: 159 cells; Gemma: 26 or 6 cells).
* **Reproduction check (gate):** with NB = 1,000 and seed 0 the script must reproduce the frozen `p_boot` of every cell
  exactly and the frozen interval bounds to 1e-9; otherwise it stops and reports the mismatch.
* **Comparisons:** frozen (NB = 1,000) vs high-resolution (NB = 200,000) verdicts per cell: uncorrected interval verdict
  and Holm label. Any disagreement is reported.
* **Metrics:** mean paired ΔCE difference (nats per prediction; higher = SAE error more harmful than random error),
  bootstrap p, Holm-adjusted p.
* **Leakage:** none possible: no model, probe or split is used; per-document sums only.
* **Files created:** `scripts/cross_model/26_posthoc_xb_highres_bootstrap.py`; this folder (`h1_highres_by_sae.csv`,
  `summary.json`, `reproduction_check.csv`). Nothing existing is modified; the script refuses to overwrite.

* **Gate amendment before any high-resolution result was read (2026-12-01):** the first run stopped at the gate because
  4 of 752 cells compared p-values by exact float equality after a CSV round-trip (e.g. 0.013 vs 0.013000000000000001;
  maximum absolute difference 0.0 after parsing, interval bounds within 1.3e-15). The p comparison now uses an absolute
  tolerance of 1e-12. No high-resolution output had been written; the failed-gate file was removed and the run repeated.

## 2. After execution

* **Run:** CPU only, 60.0 s; no model, GPU or checkpoint used. Script SHA-256 at run
  `020ef18961478737ef44670ed255c985b6143a24bb5c39e34186b11202cfa5d8`; frozen module `03_matched_splicing_analysis.py` SHA-256 `ea24704ae1c2d157a328fb5d26fb30c1cb1c67327748219f26c9a8dcdeb244f8`
  (unchanged). Input hashes are in `summary.json`.
* **Gate:** 752/752 cells reproduce the frozen p and CI exactly (`reproduction_check.csv`).
* **Resolution:** smallest attainable p = 5 × 10⁻⁶ (was 0.001); smallest Holm-adjusted p over 159 cells = 7.95 × 10⁻⁴
  (was 0.159); over 26 cells 1.3 × 10⁻⁴.

| Arm | Model, corpus | Cells | Holm-supported, NB 1,000 (frozen) | Holm-supported, NB 200,000 | Holm-contradicted, NB 200,000 | Uncorrected CI supported (1,000 → 200,000) |
|---|---|---|---|---|---|---|
| A4, 128 tokens | GPT-2, OWT-XM | 159 | 0 | **146** | 0 | 149 → 149 |
| A4, 128 tokens | GPT-2, Pile | 159 | 0 | **141** | 0 | 148 → 148 |
| A4, 128 tokens | Gemma, OWT-XM | 26 | 26 | 26 | 0 | 26 → 26 |
| A4, 128 tokens | Gemma, Pile | 26 | 23 | 23 | 0 | 23 → 23 |
| primary, 1,024 | GPT-2, OWT-XM (long-context failure; not used as evidence) | 159 | 0 | 110 | 45 | 110 → 110 |
| primary, 1,024 | GPT-2, Pile (long-context failure; not used as evidence) | 159 | 0 | 133 | 24 | 133 → 133 |
| primary, 1,024 | Gemma, OWT-XM / Pile, shared span | 26 + 26 | 26 + 26 | 26 + 26 | 0 | 52 → 52 |
| primary, 1,024 | Gemma, OWT-XM / Pile, own context | 6 + 6 | 6 + 6 | 6 + 6 | 0 | 12 → 12 |

* **Reading (exploratory, post hoc):**
  * No uncorrected interval verdict changed (0 of 752 cells), so the descriptive counts reported in the manuscript
    (297 of 318 GPT-2 and 49 of 52 Gemma cells at 128 tokens) stand.
  * At adequate resolution, Holm over the frozen families supports XB_H1 in 287 of 318 GPT-2 cells at 128 tokens; no
    GPT-2 cell there is Holm-contradicted. The frozen 0/318 was a resolution artefact, as disclosed in the A4 README.
  * Gemma Holm outcomes are unchanged; at 128 tokens the three early Pile layers (0–2) remain unsupported (layer 1
    contradicted by its uncorrected interval, not by Holm).
  * In the 1,024-token GPT-2 arm 69 cells become Holm-contradicted, consistent with the long-context failure of the
    128-token GPT-2 SAEs that led to that arm's exclusion; it remains excluded.
* **Not re-analysed:** the A4 context-change comparison (324 rows, `07_a4_context_comparison.py`), whose Holm floor is
  0.324; its uncorrected counts stay descriptive.
* **Status of verdicts:** the pre-registered XB and A4 classifications are unchanged; this analysis is reported only as a
  post hoc sensitivity result.
* **Files created:** `h1_highres_by_sae.csv` (752 rows), `reproduction_check.csv`, `summary.json`, this README;
  `scripts/cross_model/26_posthoc_xb_highres_bootstrap.py`.
