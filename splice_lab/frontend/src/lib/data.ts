import gpt2Json from '../../../data/demo_gpt2.json';
import gemmaJson from '../../../data/demo_gemma.json';
import type { Demo } from './types';

/** The two models shown on the page, in tab order. Configurations are fixed in scripts/build_demo_data.py. */
export const MODELS = [
  { key: 'gpt2', label: 'GPT-2 Small', demo: gpt2Json as unknown as Demo },
  { key: 'gemma', label: 'Gemma-2-2B', demo: gemmaJson as unknown as Demo },
] as const;

export const pct = (x: number, d = 1) => `${(100 * x).toFixed(d)}%`;

/** Signed change in percentage points, e.g. "+3.2" / "−12.0". */
export function pp(d: number): string {
  const v = (100 * d).toFixed(1);
  if (v === '0.0' || v === '-0.0') return '0.0';
  return d > 0 ? `+${v}` : `−${v.slice(1)}`;
}

/** Show a token readably: trim the leading space tokenizers carry, make newlines and empty tokens visible. */
export function tok(s: string): string {
  const t = s.replace(/\n/g, '⏎').trim();
  return t === '' ? '␣' : t;
}
