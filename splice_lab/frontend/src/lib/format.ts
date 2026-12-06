import researchJson from '../../../data/research.json';
import examplesJson from '../../../data/examples.json';
import type { Examples, Research } from './types';

/** The only two data sources of the site, both verified and committed. */
export const research = researchJson as unknown as Research;
export const examples = examplesJson as unknown as Examples;

export function fmt(x: number | null | undefined, digits = 3): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return '—';
  return x.toFixed(digits);
}

export const pct = (x: number, d = 1) => `${(100 * x).toFixed(d)}%`;

/** Show a GPT-2 token readably: trim the leading space BPE tokens carry, make newlines visible. */
export function tok(s: string): string {
  const t = s.replace(/\n/g, '⏎').trim();
  return t === '' ? '␣' : t;
}
