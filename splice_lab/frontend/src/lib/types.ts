// Shapes of splice_lab/data/*.json and of the backend responses (splice_lab/backend/service.py).

export type Evidence = 'confirmed test' | 'test' | 'validation' | 'descriptive' | 'exploratory' | 'inconclusive';
export type Arch = 'relu' | 'topk' | 'jumprelu' | 'batchtopk';
export type Outcome = 'improved' | 'no_clear_change' | 'regressed' | 'not_creditable';
export type Property = 'reconstruction' | 'information' | 'behaviour' | 'causal';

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
  persona_original_auroc: V;
  got_informative: boolean;
  causal_site: string | null;
  arch: Record<'relu' | 'topk' | 'jumprelu', LayerCell>;
}

export interface Pct { p10: number; p25: number; p50: number; p75: number; p90: number }
export interface RefArm { kl: Pct; dce: Pct; top1: Pct; n_pred_median: number }

export interface MethodRow {
  metric: string; property: Property; higher_is_better: boolean; layer: number; architecture: Arch;
  before: number; after: number; outcome: Outcome; class: string; ev: Evidence; src: string;
  pct?: number; p_holm?: number; note?: string | null; compared_with?: string;
}

export interface Method {
  id: string; name: string; layers: number[]; what: string; rows: MethodRow[];
  serves: { before: string; after: string };
  summary_key?: string; excluded?: string[]; rule?: string;
  pre_registered_verdicts?: { layer: number; architecture: Arch; truth: string; behaviour: string | null; ev: Evidence; src: string }[];
}

export interface Research {
  generated_from_git_revision: string;
  manuscript: string;
  layers: Record<'1' | '3' | '8' | '11', LayerRow>;
  within_layer: { predictor: string; outcome: string; beta: number; p_holm: number; ev: Evidence; src: string }[];
  reference_distribution: { ev: Evidence; label: string; src: string; corpus: string; by_sae: Record<string, { n_docs: number; n_seeds: number; sae: RefArm; random: RefArm }> };
  methods: Method[];
  gemma: {
    model: string;
    manuscript: {
      per_layer: { layer: number; release_l0: V; l0: V; ev: V; delta_ce_sae: V; delta_ce_random: V; kl: V; top1: V; paired_d: V }[];
      ladder: { n_saes: number; n_sae_worse_than_random: number; ratio_min: number; ratio_max: number; ev: Evidence; src: string };
    };
    post_manuscript: {
      label: string;
      m4g_causal: { layer: number; site: string; causal_share: V }[];
      registry_rows: { result: string; status: string; src: string; registry: string }[];
    };
  };
  sources: Record<string, string>;
}

export interface CatalogEntry {
  sae_id: string; layer: number; method: string; architecture: Arch; seed: number; d_sae: number;
  path: string; sha256: string; registry_family: string; reference: string;
}
export interface Catalog {
  entries: CatalogEntry[];
  methods: Record<string, { label: string; detail: string; licence: string }>;
}

export interface Metrics { n_predictions: number; ce_original: number; ce_spliced: number; delta_ce: number; kl_mean: number; top1_agreement: number }
export interface Spread { mean: number; min: number; max: number; values: number[] }
export interface TopToken {
  token_id: number; token: string; p_original: number; p_sae: number; p_identity: number;
  p_random_mean: number; p_random_min: number; p_random_max: number; rank_original: number; rank_sae: number;
}

export interface SpliceResult {
  sae_id: string; layer: number; method: string; architecture: Arch; seed: number;
  positions: 'all_non_bos' | 'final'; n_tokens: number; tokens: string[];
  final: {
    kl_sae: number; kl_identity: number; kl_random: number[]; top1_same_sae: boolean; top1_same_random_rate: number;
    argmax_token: { original: string; sae: string; identity: string; random: string[] }; top: TopToken[];
  };
  prompt: { sae: Metrics; identity: Metrics; random: Record<'delta_ce' | 'kl_mean' | 'top1_agreement', Spread>; ratio_delta_ce: number | null; ratio_kl: number | null };
  per_position: { position: number; token: string; kl_sae: number; kl_random_mean: number; top1_same_sae: boolean; spliced: boolean }[];
  site: { n: number; mse: number; explained_variance: number; nmse: number; relative_sq_error: number; cosine: number; l0: number; mean_error_norm: number; d_sae: number; positions_reconstructed: number };
  controls: { identity_max_abs_logprob_diff: number; n_random: number; random_seed: number };
  checkpoint: { path: string; sha256: string; registry_family: string; reference: string };
  provenance: Record<string, string | number | boolean>;
  warnings: string[];
  verification?: { generated_utc?: string; report_sha256?: string };
}

export interface Health {
  status: 'ok' | 'starting' | 'error'; verified: boolean; error?: string | null;
  verification?: { reason?: string; generated_utc?: string; report_sha256?: string };
  provenance?: Record<string, string | number | boolean>; catalog_size?: number;
}

export interface FallbackIndex {
  generated_utc: string; code_hash: string; prompts: { id: string; text: string; rule: string }[];
  sae_ids: string[]; files: Record<string, string>; // `${prompt_id}|${sae_id}|${positions}` -> file name
}

/** Where the numbers on screen come from. */
export type Mode = 'live' | 'recorded' | 'offline' | 'connecting';
