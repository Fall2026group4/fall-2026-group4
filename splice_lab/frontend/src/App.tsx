import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import { ApiError, getHealth, predict } from './lib/api';
import { pct, pp, small, tok } from './lib/format';
import type { Health, ModelKey, Prediction, TokenP } from './lib/types';

const TABS: { key: ModelKey; label: string }[] = [
  { key: 'gpt2', label: 'GPT-2 Small' },
  { key: 'gemma', label: 'Gemma-2-2B' },
];

const SUGGESTIONS = [
  'The cat sat on the',
  'Water freezes at zero degrees',
  'The first president of the United States was George',
  'Romeo and Juliet was written by William',
  'The capital of France is Paris, and the capital of Germany is',
];

type Run = { text: string; result: Prediction };

/** Five most likely next tokens; bars on an absolute 0–100 % scale, so small changes look small. */
function Panel({ title, tokens, sae }: { title: string; tokens: TokenP[]; sae: boolean }) {
  const [top] = tokens;
  return (
    <section
      aria-label={title}
      data-testid={sae ? 'panel-with' : 'panel-without'}
      className={`min-w-0 rounded-lg border bg-s1 p-5 ${sae ? 'border-sae/40' : 'border-line'}`}
    >
      <h2 className={`text-sm ${sae ? 'text-sae' : 'text-mute'}`}>{title}</h2>
      <p className="mt-3 flex items-baseline justify-between gap-3">
        <span className="truncate text-3xl font-semibold" data-testid="top-token">{tok(top.token)}</span>
        <span className="num text-lg text-mute">{pct(top.p)}</span>
      </p>
      <ul className="mt-5 grid gap-2">
        {tokens.map((t, i) => (
          <li key={i} className="grid grid-cols-[minmax(0,7rem)_1fr_3.5rem] items-center gap-3 text-sm">
            <span className={`truncate font-mono ${i === 0 ? 'text-fg' : 'text-mute'}`}>{tok(t.token)}</span>
            <span className="h-2 rounded-full bg-s2" aria-hidden>
              <span className={`block h-2 rounded-full transition-[width] duration-300 ${sae ? 'bg-sae' : 'bg-orig'}`} style={{ width: `${Math.max(100 * t.p, 0.5)}%` }} />
            </span>
            <span className="num text-right text-xs text-mute">{pct(t.p)}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** Every token from either list: probability without (white) and with (green) the SAE, and the change. */
function Shift({ r }: { r: Prediction }) {
  return (
    <section aria-label="Probability comparison" data-testid="shift" className="min-w-0 rounded-lg border border-line bg-s1 p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-sm text-mute">Probability comparison</h2>
        <p className="flex gap-4 text-xs text-faint" aria-hidden>
          <span className="flex items-center gap-1.5"><span className="h-1.5 w-4 rounded-full bg-orig" />without</span>
          <span className="flex items-center gap-1.5"><span className="h-1.5 w-4 rounded-full bg-sae" />with SAE</span>
          <span>Δ pp</span>
        </p>
      </div>
      <ul className="mt-4 grid gap-3">
        {r.union.map((t) => (
          <li key={t.token} data-testid="shift-row" className="grid grid-cols-[minmax(0,7rem)_1fr_4rem] items-center gap-3 text-sm">
            <span className="truncate font-mono text-mute">{tok(t.token)}</span>
            <span className="grid gap-1" title={`${pct(t.p_without)} → ${pct(t.p_with)}`}>
              <span className="h-1.5 rounded-full bg-s2"><span className="block h-1.5 rounded-full bg-orig transition-[width] duration-300" style={{ width: `${Math.max(100 * t.p_without, 0.5)}%` }} /></span>
              <span className="h-1.5 rounded-full bg-s2"><span className="block h-1.5 rounded-full bg-sae transition-[width] duration-300" style={{ width: `${Math.max(100 * t.p_with, 0.5)}%` }} /></span>
            </span>
            <span className="num text-right text-xs text-fg">{pp(t.p_with - t.p_without)}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Metric({ label, value, tip, tone, id }: { label: string; value: ReactNode; tip: string; tone?: string; id: string }) {
  return (
    <div className="group relative min-w-0 rounded-lg border border-line bg-s1 px-4 py-3" tabIndex={0} aria-describedby={`tip-${id}`} data-testid={`metric-${id}`}>
      <p className="truncate text-xs text-faint">{label}</p>
      <p className={`num mt-1 text-lg ${tone ?? 'text-fg'}`} data-testid="metric-value">{value}</p>
      <span
        id={`tip-${id}`}
        role="tooltip"
        className="pointer-events-none absolute bottom-full left-0 z-10 mb-2 w-64 max-w-[80vw] rounded border border-line2 bg-s2 px-3 py-2 text-xs text-mute hidden shadow-lg group-hover:block group-focus:block"
      >
        {tip}
      </span>
    </div>
  );
}

function Metrics({ r }: { r: Prediction }) {
  const m = r.metrics;
  const orig = tok(r.without_sae[0].token);
  return (
    <section aria-label="Metrics for this input" className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
      <Metric id="same" label="Prediction" value={m.same_top_token ? 'Preserved' : 'Changed'} tone={m.same_top_token ? 'text-good' : 'text-bad'}
        tip="Whether the model's most likely next token is the same with the SAE as without it." />
      <Metric id="conf" label="Confidence change" value={`${pp(m.confidence_change)} pp`}
        tip={`Change in the probability of “${orig}” (the top token without the SAE), in percentage points.`} />
      <Metric id="kl" label="KL divergence" value={small(m.kl)}
        tip="How much the whole next-token distribution changes: KL(without ‖ with SAE) over the full vocabulary, in nats. 0 = identical." />
      <Metric id="cos" label="Recon. cosine" value={m.cosine.toFixed(3)}
        tip="Cosine similarity between the model's activation at the last token and the SAE's reconstruction of it. 1 = same direction." />
      <Metric id="err" label="Recon. error" value={small(m.relative_error)}
        tip="Relative squared error of the reconstruction at the last token: ‖x − x̂‖² / ‖x‖². 0 = perfect." />
    </section>
  );
}

function Dots() {
  return (
    <span className="inline-flex gap-1" aria-hidden>
      {[0, 1, 2].map((i) => <span key={i} className="h-1.5 w-1.5 animate-pulse rounded-full bg-current" style={{ animationDelay: `${i * 150}ms` }} />)}
    </span>
  );
}

export function App() {
  const [model, setModel] = useState<ModelKey>('gpt2');
  const [text, setText] = useState(SUGGESTIONS[0]);
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);
  const [runs, setRuns] = useState<Partial<Record<ModelKey, Run>>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [submitted, setSubmitted] = useState<string | null>(null);
  const reqId = useRef(0);
  const box = useRef<HTMLTextAreaElement>(null);

  // Poll health until both models are ready (or failed).
  useEffect(() => {
    let alive = true;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const h = await getHealth();
        if (!alive) return;
        setHealth(h);
        setOffline(false);
        if (Object.values(h.models).some((m) => m.status === 'loading')) timer = window.setTimeout(tick, 1500);
      } catch {
        if (!alive) return;
        setOffline(true);
        timer = window.setTimeout(tick, 3000);
      }
    };
    tick();
    return () => { alive = false; window.clearTimeout(timer); };
  }, []);

  const info = health?.models[model];
  const ready = !!health?.verified && info?.status === 'ready';

  const run = useCallback(async (m: ModelKey, t: string) => {
    if (!t.trim()) { setError('Type a prompt first.'); return; }
    const id = ++reqId.current;
    setBusy(true);
    setError(null);
    setSubmitted(t);
    try {
      const result = await predict(m, t);
      if (id === reqId.current) setRuns((rs) => ({ ...rs, [m]: { text: t, result } }));
    } catch (e) {
      if (id === reqId.current) {
        setError(e instanceof ApiError ? e.message : 'Something went wrong. Please try again.');
        setRuns((rs) => { const n = { ...rs }; delete n[m]; return n; });
      }
    } finally {
      if (id === reqId.current) setBusy(false);
    }
  }, []);

  // First prediction as soon as the model is ready; on a tab switch, rerun the last submitted prompt on the new model.
  useEffect(() => {
    if (!ready) return;
    const target = submitted ?? text;
    if (runs[model]?.text !== target) run(model, target);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, model]);

  const submit = () => { if (ready && !busy) run(model, text); };
  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); submit(); }
  };
  const onTabKey = (ev: KeyboardEvent) => {
    if (ev.key !== 'ArrowRight' && ev.key !== 'ArrowLeft') return;
    const i = TABS.findIndex((t) => t.key === model);
    const next = TABS[(i + (ev.key === 'ArrowRight' ? 1 : TABS.length - 1)) % TABS.length].key;
    setModel(next);
    document.getElementById(`tab-${next}`)?.focus();
  };

  // Auto-grow the input.
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 240)}px`;
  }, [text]);

  const current = runs[model];
  const r = current?.result;
  const stale = !!r && (busy || current.text !== text);
  const status = offline
    ? 'Inference server unavailable'
    : !health ? 'Connecting…'
    : !health.verified ? 'Inference is not verified for this code'
    : info?.status === 'loading' ? `Loading ${info.label}…`
    : info?.status === 'error' ? `${info.label} is unavailable`
    : null;

  return (
    <div className="mx-auto max-w-page px-6 pb-16">
      <header className="flex flex-wrap items-center justify-between gap-4 py-6">
        <h1 className="font-semibold">SAE Faithfulness</h1>
        <div role="tablist" aria-label="Model" className="flex rounded-lg border border-line bg-s1 p-1" onKeyDown={onTabKey}>
          {TABS.map((x) => (
            <button
              key={x.key}
              id={`tab-${x.key}`}
              role="tab"
              type="button"
              aria-selected={x.key === model}
              aria-controls="playground"
              tabIndex={x.key === model ? 0 : -1}
              onClick={() => setModel(x.key)}
              className={`rounded px-4 py-1.5 text-sm transition-colors ${x.key === model ? 'bg-s2 text-fg' : 'text-mute hover:text-fg'}`}
            >
              {x.label}
            </button>
          ))}
        </div>
      </header>

      <main id="playground" role="tabpanel" aria-labelledby={`tab-${model}`} className="mx-auto max-w-4xl">
        <form
          className="rounded-lg border border-line bg-s1 p-3 transition-colors focus-within:border-line2"
          onSubmit={(e) => { e.preventDefault(); submit(); }}
        >
          <label htmlFor="prompt" className="sr-only">Prompt</label>
          <textarea
            id="prompt"
            ref={box}
            rows={1}
            value={text}
            maxLength={health?.max_chars ?? 4000}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={onKey}
            placeholder="Type the start of a sentence…"
            className="block w-full resize-none bg-transparent px-2 py-2 text-xl text-fg placeholder:text-faint focus:outline-none"
            data-testid="input"
          />
          <div className="mt-2 flex items-center justify-between gap-3 px-2">
            <p className="min-w-0 truncate text-xs text-faint" data-testid="status" aria-live="polite">
              {status ?? (r && !stale ? `${r.n_tokens} token${r.n_tokens === 1 ? '' : 's'} · ${Math.round(r.elapsed_ms)} ms` : 'Enter to predict · Shift+Enter for a new line')}
            </p>
            <button
              type="submit"
              disabled={!ready || busy}
              data-testid="predict"
              className="flex h-9 min-w-[6.5rem] items-center justify-center gap-2 rounded-lg bg-sae px-4 text-sm font-semibold text-bg transition-opacity disabled:opacity-40"
            >
              {busy ? <Dots /> : 'Predict'}
            </button>
          </div>
        </form>

        <div className="mt-3 flex flex-wrap gap-2" aria-label="Suggested prompts">
          {SUGGESTIONS.map((s) => (
            <button
              key={s}
              type="button"
              data-testid="suggestion"
              onClick={() => { setText(s); if (ready && !busy) run(model, s); }}
              className="max-w-full truncate rounded-full border border-line px-3 py-1 text-xs text-mute transition-colors hover:border-line2 hover:text-fg"
            >
              {s}
            </button>
          ))}
        </div>

        {error && <p role="alert" className="mt-4 text-sm text-bad" data-testid="error">{error}</p>}

        {r ? (
          <div className={`mt-8 grid gap-4 transition-opacity duration-200 ${stale ? 'opacity-50' : ''}`} data-testid="results" aria-busy={busy}>
            <div className="grid gap-4 sm:grid-cols-2">
              <Panel title="Without SAE" tokens={r.without_sae} sae={false} />
              <Panel title="With SAE" tokens={r.with_sae} sae />
            </div>
            <Shift r={r} />
            <Metrics r={r} />
          </div>
        ) : (
          (busy || (!error && status)) && (
            <div className="mt-8 grid gap-4 sm:grid-cols-2" aria-hidden data-testid="skeleton">
              {[0, 1].map((i) => <div key={i} className="h-64 animate-pulse rounded-lg border border-line bg-s1" />)}
            </div>
          )
        )}

        {info && (
          <p className="mt-6 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-faint" data-testid="heldout">
            <span className="rounded-full border border-line px-2 py-0.5 text-mute">Held-out</span>
            <span>
              {info.sae} at layer {info.layer} keeps the top prediction on{' '}
              <span className="num text-mute">{pct(info.reference.top1_agreement)}</span> of{' '}
              {info.reference.n_predictions.toLocaleString('en-US')} {info.reference.ev} tokens (not your input)
            </span>
          </p>
        )}
      </main>
    </div>
  );
}
