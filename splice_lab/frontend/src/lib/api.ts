import type { Health, ModelKey, Prediction } from './types';

export class ApiError extends Error {}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError('The inference server is not reachable.');
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) throw new ApiError((body && typeof body.detail === 'string' && body.detail) || `Request failed (${res.status}).`);
  return body as T;
}

export const getHealth = () => call<Health>('/api/health');

export const predict = (model: ModelKey, text: string) =>
  call<Prediction>('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model, text }) });
