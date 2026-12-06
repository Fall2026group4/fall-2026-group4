// Shapes of the playground API (splice_lab/backend/server.py). Every prediction is computed live for the submitted text.

export type ModelKey = 'gpt2' | 'gemma';
export type Arch = 'relu' | 'topk' | 'jumprelu';

export interface TokenP { token: string; p: number }

export interface Metrics {
  kl: number;                  // KL(original || SAE), nats, full vocabulary, final position
  same_top_token: boolean;     // final position
  confidence_change: number;   // p_SAE(original top token) - p_original(same token), final position
  cosine: number;              // mean cos(x, x_hat) over the prompt's replaced tokens
  normalized_error: number;    // ||x - x_hat||^2 / ||x||^2 over the prompt's replaced tokens
  l0: number;                  // mean active features per replaced token
}

export type SaeResult =
  | { arch: Arch; available: true; top: TokenP[]; metrics: Metrics }
  | { arch: Arch; available: false; reason: string };

export interface Prediction {
  model: ModelKey;
  n_tokens: number;
  tokens: string[];
  original_top: TokenP;
  saes: SaeResult[];
  elapsed_ms: number;
}

export interface SaeInfo {
  arch: Arch;
  available: boolean;
  width?: number;
  layer?: number;
  reason?: string;
  heldout?: { top1_agreement: number; n_predictions: number; l0: number; data: string; ev: string };
}

export interface ModelInfo { label: string; max_tokens: number; status: 'loading' | 'ready' | 'error'; saes: SaeInfo[] | null }

export interface Health { verified: boolean; max_chars: number; models: Record<ModelKey, ModelInfo> }
