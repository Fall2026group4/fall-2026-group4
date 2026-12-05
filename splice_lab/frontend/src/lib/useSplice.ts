import { useEffect, useRef, useState } from 'react';
import { api, ApiError, fallbackKey, staticData } from './api';
import { useApp } from './state';
import type { SpliceResult } from './types';

export type SpliceState =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'done'; data: SpliceResult; source: 'live' | 'recorded' }
  | { status: 'error'; message: string; kind: 'input' | 'unverified' | 'server' | 'network' | 'not_recorded' };

export const N_RANDOM = 8;

/** One splice computation, from the live backend or, in recorded mode, from the verified recordings. */
export function useSplice(text: string, saeId: string | null, positions: 'all_non_bos' | 'final', run: number) {
  const { mode, fallback } = useApp();
  const [state, setState] = useState<SpliceState>({ status: 'idle' });
  const seq = useRef(0);

  useEffect(() => {
    if (!saeId || run === 0 || mode === 'connecting') return;
    const my = ++seq.current;
    const set = (s: SpliceState) => my === seq.current && setState(s);
    set({ status: 'loading' });
    if (mode === 'live') {
      api
        .nextToken({ text, sae_id: saeId, positions, n_random: N_RANDOM, top_k: 10 })
        .then((data) => set({ status: 'done', data, source: 'live' }))
        .catch((e: ApiError) =>
          set({
            status: 'error',
            message: e.message,
            kind: e.status === 400 || e.status === 422 ? 'input' : e.status === 503 ? 'unverified' : e.status === 0 ? 'network' : 'server',
          }),
        );
      return;
    }
    const p = fallback?.prompts.find((q) => q.text === text);
    const file = p && fallback?.files[fallbackKey(p.id, saeId, positions)];
    if (!file) {
      set({ status: 'error', kind: 'not_recorded', message: 'This prompt and SAE combination was not recorded. Pick a recorded prompt, or reconnect the backend.' });
      return;
    }
    staticData
      .fallback(file)
      .then((data) => set({ status: 'done', data, source: 'recorded' }))
      .catch((e: Error) => set({ status: 'error', kind: 'network', message: e.message }));
    // Only `run` triggers a computation; callers bump it after any input change, so each change sends exactly one request.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run]);

  return state;
}
