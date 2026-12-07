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

export interface Health {
  verified: boolean;
  max_chars: number;
  models: Record<ModelKey, ModelInfo>;
  generation?: { verified: boolean; lengths: number[]; limits: Record<ModelKey, number>; presets?: Partial<Record<DecodingName, Preset>> };
}

// ---------------------------------------------------------------------------------------- paragraph generation
export type GenLength = 64 | 128 | 256;
export type DecodingName = 'greedy' | 'sample';
/** Decoding settings, identical for every stream of a request (backend ``generation.Decoding``). */
export interface Decoding { method: 'greedy' | 'sample'; temperature: number; top_k: number; top_p: number; repetition_penalty: number; seed: number }
export interface Preset extends Decoding { label: string }
export type StreamName = 'original' | Arch;
export type Stop = 'eos' | 'length' | 'context_limit';

/** Free-running: each model continues its own text (descriptive only). */
export interface StreamResult {
  text: string;
  n_generated: number;
  stop: Stop;
  identical_prefix: number;          // tokens equal to the original model's before the first difference
  identical_all: boolean;
  repeated_4gram_rate: number | null;
}

/** Teacher-forced on the original model's continuation: every model sees the same prefixes. */
export interface TeacherForced {
  n_positions: number;
  kl: number;                        // mean KL(original || SAE) per generated position, nats
  kl_first: number;                  // at the last prompt token (= next-token KL)
  top1_agreement: number;
  nll_increase: number;              // nats/token on the original's tokens
  cosine: number;
  normalized_error: number;
  l0: number;
}

export interface Generation {
  model: ModelKey;
  n_prompt: number;
  requested: number;
  budget: number;
  context_cut: boolean;
  limit: number;
  decoding: Decoding | string;     // recordings made before the decoding options say 'greedy'
  streams: Partial<Record<StreamName, StreamResult>>;
  teacher_forced: Partial<Record<Arch, TeacherForced>>;
  timing: { prefill_ms: number; decode_ms: number; ms_per_token: number; metrics_ms: number };
}

export interface GenStart { n_prompt: number; budget: number; requested: number; context_cut: boolean; streams: StreamName[]; prefill_ms: number }
export interface GenStep { i: number; deltas: Partial<Record<StreamName, { at: number; text: string }>> }
