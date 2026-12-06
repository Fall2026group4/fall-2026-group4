export const pct = (x: number, d = 1) => `${(100 * x).toFixed(d)}%`;

/** Signed change in percentage points: "+3.2", "−12.0"; small changes keep two decimals, rounding to zero shows "0.0". */
export function pp(d: number): string {
  const a = Math.abs(100 * d);
  const v = a < 0.095 ? a.toFixed(2) : a.toFixed(1);
  if (Number(v) === 0) return '0.0';
  return `${d > 0 ? '+' : '−'}${v}`;
}

/** Small positive values readably: 3 significant digits, scientific below 0.001 ("4.2×10⁻⁵"). */
export function small(x: number): string {
  if (x === 0) return '0';
  if (Math.abs(x) >= 0.001) return String(Number(x.toPrecision(3)));
  const [m, e] = x.toExponential(1).split('e');
  const sup = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' } as Record<string, string>;
  return `${m}×10${e.replace('+', '').split('').map((c) => sup[c] ?? c).join('')}`;
}

/** Show a token readably: trim the leading space tokenizers carry, make newlines and empty tokens visible. */
export function tok(s: string): string {
  const t = s.replace(/\n/g, '⏎').trim();
  return t === '' ? '␣' : t;
}
