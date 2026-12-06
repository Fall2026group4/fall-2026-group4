// Shapes of the playground API (splice_lab/backend/server.py). Every prediction is computed live for the submitted text.

export type ModelKey = 'gpt2' | 'gemma';

export interface TokenP { token: string; p: number }

/** A token from either top-5 list, with its probability without and with the SAE. */
export interface TokenPair { token: string; p_without: number; p_with: number }

export interface Metrics {
  same_top_token: boolean;
  confidence_change: number;   // p_with(original top token) - p_without(same token)
  kl: number;                  // KL(p_without || p_with), nats, full vocabulary, final position
  cosine: number;              // cos(x, x_hat) at the last token
  relative_error: number;      // ||x - x_hat||^2 / ||x||^2 at the last token
}

export interface Prediction {
  model: ModelKey;
  n_tokens: number;
  tokens: string[];
  without_sae: TokenP[];
  with_sae: TokenP[];
  union: TokenPair[];
  metrics: Metrics;
  elapsed_ms: number;
}

export interface ModelInfo {
  label: string;
  max_tokens: number;
  layer: number;
  sae: string;
  status: 'loading' | 'ready' | 'error';
  reference: { top1_agreement: number; n_predictions: number; data: string; ev: string };
}

export interface Health { verified: boolean; max_chars: number; models: Record<ModelKey, ModelInfo> }
