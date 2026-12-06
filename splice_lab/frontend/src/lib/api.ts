import type { Health, ModelKey, Prediction } from './types';

export class ApiError extends Error {}

async function call<T>(path: string, init: RequestInit = {}, timeoutMs = 10_000): Promise<T> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  let res: Response;
  let body: { detail?: unknown } | null;
  try {
    res = await fetch(path, { ...init, signal: ctrl.signal });
    body = await res.json().catch(() => null);
  } catch {
    throw new ApiError(ctrl.signal.aborted
      ? `The server did not answer within ${timeoutMs / 1000} s. It may be busy; please try again.`
      : 'The inference server is not reachable.');
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) throw new ApiError((body && typeof body.detail === 'string' && body.detail) || `Request failed (${res.status}).`);
  return body as T;
}

export const getHealth = () => call<Health>('/api/health');

export const predict = (model: ModelKey, text: string) =>
  call<Prediction>('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model, text }) }, 60_000);
