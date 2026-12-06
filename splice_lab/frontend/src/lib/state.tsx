// App-wide state: verified static data, backend health, the data mode and the shared Splice Lab selection.
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import { api, staticData } from './api';
import type { Arch, Catalog, FallbackIndex, Health, Mode, Research } from './types';

export interface Selection { layer: number; method: string; arch: Arch; seed: number }

interface Ctx {
  research: Research | null;
  catalog: Catalog | null;
  fallback: FallbackIndex | null;
  health: Health | null;
  mode: Mode;
  forceRecorded: boolean;
  setForceRecorded: (b: boolean) => void;
  loadError: string | null;
  sel: Selection;
  setSel: (s: Selection) => void;
  prompt: string;
  setPrompt: (p: string) => void;
}

const C = createContext<Ctx | null>(null);
export const DEFAULT_PROMPT = 'The capital of France is Paris, and the capital of Germany is';

export function AppState({ children }: { children: ReactNode }) {
  const [research, setResearch] = useState<Research | null>(null);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [fallback, setFallback] = useState<FallbackIndex | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [reachable, setReachable] = useState<boolean | null>(null);
  const [forceRecorded, setForceRecorded] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [sel, setSel] = useState<Selection>({ layer: 8, method: 'base', arch: 'topk', seed: 42 });
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT);

  useEffect(() => {
    Promise.all([staticData.research(), staticData.catalog()])
      .then(([r, c]) => {
        setResearch(r);
        setCatalog(c);
      })
      .catch((e: Error) => setLoadError(`Verified data could not be loaded: ${e.message}`));
    staticData.fallbackIndex().then(setFallback).catch(() => setFallback(null));
  }, []);

  const poll = useCallback(() => {
    api
      .health()
      .then((h) => {
        setHealth(h);
        setReachable(true);
      })
      .catch(() => {
        setHealth(null);
        setReachable(false);
      });
  }, []);

  // Poll every 2 s until the backend is up and verified (so the chip turns LIVE soon after a cold start), then every 8 s.
  const backendLive = health?.status === 'ok' && !!health.verified;
  useEffect(() => {
    poll();
    const t = setInterval(poll, backendLive ? 8000 : 2000);
    return () => clearInterval(t);
  }, [poll, backendLive]);

  const mode: Mode = useMemo(() => {
    if (!forceRecorded && health?.status === 'ok' && health.verified) return 'live';
    if (reachable === null && !forceRecorded) return 'connecting';
    return fallback ? 'recorded' : 'offline';
  }, [forceRecorded, health, reachable, fallback]);

  const value = { research, catalog, fallback, health, mode, forceRecorded, setForceRecorded, loadError, sel, setSel, prompt, setPrompt };
  return <C.Provider value={value}>{children}</C.Provider>;
}

export function useApp() {
  const c = useContext(C);
  if (!c) throw new Error('useApp outside AppState');
  return c;
}
