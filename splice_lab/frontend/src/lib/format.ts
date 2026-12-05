import type { Arch, Evidence, Outcome } from './types';

export const ARCH: Record<Arch, string> = { relu: 'ReLU', topk: 'TopK', jumprelu: 'JumpReLU', batchtopk: 'BatchTopK' };

export function fmt(x: number | null | undefined, digits = 3): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return '—';
  if (x !== 0 && Math.abs(x) < 10 ** -digits) return x.toExponential(1);
  return x.toFixed(digits);
}

export const pct = (x: number, d = 1) => `${(100 * x).toFixed(d)}%`;

export const EVIDENCE: Record<Evidence, { label: string; title: string }> = {
  'confirmed test': { label: 'Confirmed test', title: 'Pre-registered, run once on held-out data, passed its confirmation rule' },
  test: { label: 'Test', title: 'Held-out data, run once; not confirmed or fragile' },
  validation: { label: 'Validation', title: 'Development split. A validation finding, not a confirmed held-out result' },
  descriptive: { label: 'Descriptive', title: 'Shown for context; the original reader is not informative enough for an inferential claim' },
  exploratory: { label: 'Exploratory', title: 'Not pre-registered' },
  inconclusive: { label: 'Inconclusive', title: 'The pre-registered test could not decide' },
};

export const OUTCOME: Record<Outcome, { label: string; cls: string; glyph: string }> = {
  improved: { label: 'Improved', cls: 'text-good', glyph: '↑' },
  no_clear_change: { label: 'No clear change', cls: 'text-mute', glyph: '=' },
  regressed: { label: 'Got worse', cls: 'text-bad', glyph: '↓' },
  not_creditable: { label: 'Not creditable', cls: 'text-warn', glyph: '×' },
};

/** Clean a GPT-2 BPE token for display: show leading spaces and newlines explicitly. */
export function tok(s: string): string {
  return s.replace(/\n/g, '⏎').replace(/^ /, '␣');
}

export const shortHash = (h?: string | null) => (h ? h.slice(0, 8) : '—');
