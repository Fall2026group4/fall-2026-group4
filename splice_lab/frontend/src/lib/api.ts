// Backend client. All scientific numbers on the page come from one of three places:
//  * LIVE: POST /v1/next-token on the verified FastAPI backend (proxied by Vite);
//  * RECORDED: /fallback/*.json, outputs of the same verified backend saved by record_fallback.py;
//  * PRECOMPUTED: /research.json, written by splice_lab/scripts/export_research.py from committed result files.
import type { Catalog, FallbackIndex, Health, Research, SpliceResult } from './types';

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

async function getJson<T>(url: string, init?: RequestInit, timeoutMs = 20000): Promise<T> {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch(url, { ...init, signal: ctl.signal });
    const body = await r.json().catch(() => null);
    if (!r.ok) throw new ApiError((body && (body.detail as string)) || `HTTP ${r.status}`, r.status);
    return body as T;
  } catch (e) {
    if (e instanceof ApiError) throw e;
    if ((e as Error).name === 'AbortError') throw new ApiError('The backend did not answer in time.', 0);
    throw new ApiError('Cannot reach the backend.', 0);
  } finally {
    clearTimeout(t);
  }
}

export const api = {
  health: () => getJson<Health>('/v1/health', undefined, 5000),
  nextToken: (body: { text: string; sae_id: string; positions: 'all_non_bos' | 'final'; n_random: number; top_k: number }) =>
    getJson<SpliceResult>('/v1/next-token', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
};

export const staticData = {
  research: () => getJson<Research>('/research.json'),
  catalog: () => getJson<Catalog>('/catalog.json'),
  fallbackIndex: () => getJson<FallbackIndex>('/fallback/index.json'),
  fallback: (file: string) => getJson<SpliceResult>(`/fallback/${file}`),
  verification: () => getJson<{ generated_utc: string; code_hash: string; all_critical_passed: boolean; gates: { id: string; name: string; passed: boolean }[] }>('/verification_report.json'),
};

export function fallbackKey(promptId: string, saeId: string, positions: string) {
  return `${promptId}|${saeId}|${positions}`;
}
