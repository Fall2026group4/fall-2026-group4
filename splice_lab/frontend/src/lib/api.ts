import type { GenLength, GenStart, GenStep, Generation, Health, ModelKey, Prediction, Decoding } from './types';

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

export type GenEvent = { kind: 'start'; data: GenStart } | { kind: 'step'; data: GenStep } | { kind: 'done'; data: Generation };

/** The visitor pressed Stop. */
export class Aborted extends Error {}

/** Streamed paragraph generation (server-sent events over a POST). Rejects with ApiError on failure, with Aborted if
 *  ``signal`` fires, and with ApiError if no event arrives for ``idleMs``. */
export async function generate(model: ModelKey, text: string, maxNew: GenLength, decoding: Decoding, onEvent: (e: GenEvent) => void,
                               signal: AbortSignal, idleMs = 30_000): Promise<Generation> {
  const ctrl = new AbortController();
  let idle = false;
  let timer = setTimeout(() => { idle = true; ctrl.abort(); }, idleMs);
  const rearm = () => { clearTimeout(timer); timer = setTimeout(() => { idle = true; ctrl.abort(); }, idleMs); };
  const stop = () => ctrl.abort();
  signal.addEventListener('abort', stop);
  const fail = (): never => {
    if (signal.aborted) throw new Aborted('stopped');
    if (idle) throw new ApiError(`The server sent nothing for ${idleMs / 1000} s. It may be busy; please try again.`);
    throw new ApiError('The inference server is not reachable.');
  };
  try {
    let res: Response;
    try {
      res = await fetch('/api/generate', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                           body: JSON.stringify({ model, text, max_new: maxNew, decoding }), signal: ctrl.signal });
    } catch {
      return fail();
    }
    if (!res.ok || !res.body) {
      const body = await res.json().catch(() => null);
      throw new ApiError((body && typeof body.detail === 'string' && body.detail) || `Request failed (${res.status}).`);
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    let done: Generation | null = null;
    for (;;) {
      let chunk: ReadableStreamReadResult<Uint8Array>;
      try {
        chunk = await reader.read();
      } catch {
        return fail();
      }
      if (chunk.done) break;
      rearm();
      buf += dec.decode(chunk.value, { stream: true });
      let i: number;
      while ((i = buf.indexOf('\n\n')) >= 0) {
        const block = buf.slice(0, i);
        buf = buf.slice(i + 2);
        const kind = /^event: (.*)$/m.exec(block)?.[1];
        const data = JSON.parse(/^data: (.*)$/m.exec(block)?.[1] ?? 'null');
        if (kind === 'error') throw new ApiError(data?.message ?? 'Generation failed; please try again.');
        if (kind === 'done') done = data as Generation;
        if (kind === 'start' || kind === 'step' || kind === 'done') onEvent({ kind, data } as GenEvent);
      }
    }
    if (!done) throw new ApiError('The generation stopped before it finished; please try again.');
    return done;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener('abort', stop);
  }
}

