// Shape of the two verified data files the site is built from (imported at build time, no runtime API):
// splice_lab/data/demo_gpt2.json and demo_gemma.json, written by splice_lab/scripts/build_demo_data.py.
// Provenance and verification details stay in those files and in splice_lab/README.md; the page shows predictions only.

export interface TokenP { token: string; p: number }

/** A token from either top-5 list, with its probability without and with the SAE. */
export interface TokenPair { token: string; p_without: number; p_with: number }

export interface Example {
  prompt: string;
  without_sae: TokenP[];
  with_sae: TokenP[];
  union: TokenPair[];
  same_top_token: boolean;
  kl_final: number;
}

export interface Demo {
  model: string;
  hook: string;
  sae: { id: string; family: string; layer: number; architecture: 'topk' | 'jumprelu'; width: number };
  reference: { top1_agreement: number; n_predictions: number; data: string; ev: string; src: string };
  check: { max_abs_prob_diff: number; tolerance_prob: number };
  examples: Example[];
}
