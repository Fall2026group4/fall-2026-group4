// Shapes of the two verified data files the site is built from (imported at build time, no runtime API):
//  * splice_lab/data/research.json  written by scripts/export_research.py from committed result files;
//  * splice_lab/data/examples.json  written by scripts/build_examples.py (verified backend + independent check).

export type Evidence = 'confirmed test' | 'test' | 'validation' | 'descriptive' | 'exploratory' | 'inconclusive';
export type Arch = 'relu' | 'topk' | 'jumprelu' | 'batchtopk';
export type Outcome = 'improved' | 'no_clear_change' | 'regressed' | 'not_creditable';

/** A verified research number: value, seed sd, evidence label and the result file it was read from. */
export interface V {
  v: number;
  sd: number | null;
  ev: Evidence;
  src: string;
  [extra: string]: unknown;
}

export interface LayerCell {
  ev?: V; nmse?: V; l0?: V;
  delta_ce?: V; kl?: V; top1?: V; delta_ce_random?: V; damage_ratio?: V;
  got_refit_gap?: V; got_frozen_gap?: V; got_frozen_gap_noise?: V; persona_refit_gap?: V;
  causal_share?: V;
}

export interface LayerRow {
  hook: string;
  got_original_auroc: V;
  got_informative: boolean;
  causal_site: string | null;
  arch: Record<'relu' | 'topk' | 'jumprelu', LayerCell>;
}

export interface MethodRow {
  metric: string; property: string; higher_is_better: boolean; layer: number; architecture: Arch;
  before: number; after: number; outcome: Outcome; ev: Evidence; src: string; pct?: number;
}

export interface Method { id: string; name: string; layers: number[]; what: string; rows: MethodRow[] }

export interface Research {
  generated_from_git_revision: string;
  manuscript: string;
  layers: Record<'1' | '3' | '8' | '11', LayerRow>;
  methods: Method[];
  gemma: { manuscript: { ladder: { n_saes: number; n_sae_worse_than_random: number; ratio_min: number; ratio_max: number; ev: Evidence; src: string } } };
  sources: Record<string, string>;
}

export interface TokenP { token: string; p: number }

export interface Example {
  prompt: string;
  without_sae: TokenP[];
  with_sae: TokenP[];
  same_top_token: boolean;
  kl_final: number;
  n_tokens: number;
}

export interface Examples {
  generated_utc: string;
  model: string;
  hook: string;
  sae: { id: string; layer: number; architecture: Arch; seed: number; width: number; k: number; checkpoint: string; sha256: string };
  reference: { top1_agreement: number; n_predictions: number; ev: Evidence; src: string; src_sha256: string };
  check: { independent_path: string; max_abs_prob_diff: number; max_abs_kl_diff: number; tolerance_prob: number };
  verification: { code_hash: string; report_generated_utc: string };
  examples: Example[];
}
