import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import { ApiError, getHealth, predict } from './lib/api';
import { pct, pp, small, tok } from './lib/format';
import type { Arch, Health, Metrics, ModelKey, Prediction, SaeInfo, SaeResult } from './lib/types';

const TABS: { key: ModelKey; label: string }[] = [
  { key: 'gpt2', label: 'GPT-2 Small' },
  { key: 'gemma', label: 'Gemma-2-2B' },
];

const ARCH: Record<Arch, { label: string; text: string; bar: string; border: string }> = {
  relu: { label: 'ReLU SAE', text: 'text-relu', bar: 'bg-relu', border: 'border-relu/40' },
  topk: { label: 'TopK SAE', text: 'text-topk', bar: 'bg-topk', border: 'border-topk/40' },
  jumprelu: { label: 'JumpReLU SAE', text: 'text-jump', bar: 'bg-jump', border: 'border-jump/40' },
};
const ARCHS: Arch[] = ['relu', 'topk', 'jumprelu'];

const SUGGESTIONS = [
  'The cat sat on the',
  'Water freezes at zero degrees',
  'The first president of the United States was George',
  'Romeo and Juliet was written by William',
  'The capital of France is Paris, and the capital of Germany is',
];

type Run = { text: string; result: Prediction };

/** One SAE's next-token prediction: top token and five alternatives, bars on an absolute 0–100 % scale. */
function Panel({ s, model }: { s: SaeResult; model: string }) {
  const a = ARCH[s.arch];
  if (!s.available) {
    return (
      <section aria-label={a.label} data-testid={`panel-${s.arch}`} className="flex min-h-[15rem] min-w-0 flex-col rounded-lg border border-dashed border-line p-5">
        <h2 className="text-sm text-faint">{a.label}</h2>
        <p className="m-auto text-center text-sm text-faint" data-testid="unavailable">Not available for {model}</p>
      </section>
    );
  }
  const [top] = s.top;
  return (
    <section aria-label={a.label} data-testid={`panel-${s.arch}`} className={`min-w-0 rounded-lg border bg-s1 p-5 ${a.border}`}>
      <h2 className={`text-sm ${a.text}`}>{a.label}</h2>
      <p className="mt-3 flex items-baseline justify-between gap-3">
        <span className="truncate text-3xl font-semibold" data-testid="top-token">{tok(top.token)}</span>
        <span className="num text-lg text-mute">{pct(top.p)}</span>
      </p>
      <ul className="mt-5 grid gap-2">
        {s.top.map((t, i) => (
          <li key={i} className="grid grid-cols-[minmax(0,6rem)_1fr_3.25rem] items-center gap-3 text-sm">
            <span className={`truncate font-mono ${i === 0 ? 'text-fg' : 'text-mute'}`}>{tok(t.token)}</span>
            <span className="h-2 rounded-full bg-s2" aria-hidden>
              <span className={`block h-2 rounded-full transition-[width] duration-300 ${a.bar}`} style={{ width: `${Math.max(100 * t.p, 0.5)}%` }} />
            </span>
            <span className="num text-right text-xs text-mute">{pct(t.p)}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Label({ children, tip, id }: { children: ReactNode; tip: string; id: string }) {
  return (
    <span className="group relative inline-block cursor-help" tabIndex={0} aria-describedby={`tip-${id}`} title={tip}>
      <span className="border-b border-dotted border-line2">{children}</span>
      <span
        id={`tip-${id}`}
        role="tooltip"
        className="pointer-events-none absolute bottom-full left-0 z-10 mb-2 hidden w-64 max-w-[70vw] rounded border border-line2 bg-s2 px-3 py-2 text-left text-xs font-normal normal-case tracking-normal text-mute shadow-lg group-hover:block group-focus:block"
      >
        {tip}
      </span>
    </span>
  );
}

type Row = { id: string; label: string; tip: string; cell: (m: Metrics) => ReactNode };

function Comparison({ r, saes }: { r: Prediction; saes: SaeInfo[] | null }) {
  const orig = tok(r.original_top.token);
  const rows: Row[] = [
    { id: 'same', label: 'Top token preserved', tip: `Whether the SAE's most likely next token equals the original model's (“${orig}”).`,
      cell: (m) => <span className={m.same_top_token ? 'text-good' : 'text-bad'}>{m.same_top_token ? 'Yes' : 'No'}</span> },
    { id: 'conf', label: 'Confidence change', tip: `Change in the probability of “${orig}” with the SAE, in percentage points.`,
      cell: (m) => `${pp(m.confidence_change)} pp` },
    { id: 'kl', label: 'KL divergence ↓', tip: 'How much the whole next-token distribution changes: KL(original ‖ SAE) over the full vocabulary, in nats. 0 = identical.',
      cell: (m) => small(m.kl) },
    { id: 'cos', label: 'Cosine similarity ↑', tip: 'Mean cosine between each activation of your prompt and its SAE reconstruction. 1 = same direction.',
      cell: (m) => m.cosine.toFixed(3) },
    { id: 'err', label: 'Normalized error ↓', tip: 'Reconstruction error of your prompt’s activations: ‖x − x̂‖² / ‖x‖². 0 = perfect.',
      cell: (m) => small(m.normalized_error) },
    { id: 'l0', label: 'Active features (L0)', tip: 'Average number of SAE features active per token of your prompt.',
      cell: (m) => m.l0.toFixed(1) },
  ];
  const info = (a: Arch) => saes?.find((s) => s.arch === a);
  return (
    <section aria-label="Comparison" className="min-w-0 rounded-lg border border-line bg-s1 p-5" data-testid="comparison">
      <p className="text-sm text-mute" data-testid="original">
        Original model: <span className="font-mono text-fg">{orig}</span> <span className="num">{pct(r.original_top.p)}</span>
      </p>
      <div className="mt-3">
        <table className="w-full table-fixed border-collapse text-xs sm:text-sm">
          <thead>
            <tr className="text-left text-xs text-faint">
              <th className="w-[34%] py-2 pr-2 font-normal sm:pr-4" />
              {ARCHS.map((a) => <th key={a} className={`py-2 pr-1 text-right font-normal sm:pr-4 ${ARCH[a].text}`}>{ARCH[a].label.replace(' SAE', '')}</th>)}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.id} className="border-t border-line" data-testid={`row-${row.id}`}>
                <td className="py-2 pr-2 text-mute sm:pr-4"><Label id={row.id} tip={row.tip}>{row.label}</Label></td>
                {r.saes.map((s) => (
                  <td key={s.arch} className="num py-2 pr-1 text-right sm:pr-4" data-testid={`cell-${row.id}-${s.arch}`}>
                    {s.available ? row.cell(s.metrics) : <span className="text-faint">—</span>}
                  </td>
                ))}
              </tr>
            ))}
            <tr className="border-t border-line" data-testid="row-heldout">
              <td className="py-2 pr-2 text-faint sm:pr-4">
                <Label id="heldout" tip="Measured once on held-out validation text, not on your input: how often the SAE keeps the model's top token.">
                  Held-out top-1 agreement
                </Label>
              </td>
              {ARCHS.map((a) => {
                const h = info(a)?.heldout;
                return (
                  <td key={a} className="num py-2 pr-1 text-right text-faint sm:pr-4" data-testid={`cell-heldout-${a}`}>
                    {h ? pct(h.top1_agreement) : '—'}
                  </td>
                );
              })}
            </tr>
          </tbody>
        </table>
      </div>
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
  // Predictions wait until every model has loaded: a request sent while another model is still loading in the same
  // process can take ~50 s instead of ~0.2 s.
  const loadingOther = health ? Object.values(health.models).find((m) => m !== info && m.status === 'loading') : undefined;
  const ready = !!health?.verified && info?.status === 'ready' && !loadingOther;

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
    : loadingOther ? `Loading ${loadingOther.label}…`
    : null;
  const label = TABS.find((t) => t.key === model)!.label;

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

      <main id="playground" role="tabpanel" aria-labelledby={`tab-${model}`}>
        <div className="mx-auto max-w-3xl">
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
        </div>

        {r ? (
          <div className={`mt-8 grid gap-4 transition-opacity duration-200 ${stale ? 'opacity-50' : ''}`} data-testid="results" aria-busy={busy}>
            <div className="grid gap-4 md:grid-cols-3">
              {r.saes.map((s) => <Panel key={s.arch} s={s} model={label} />)}
            </div>
            <Comparison r={r} saes={info?.saes ?? null} />
          </div>
        ) : (
          (busy || (!error && status)) && (
            <div className="mt-8 grid gap-4 md:grid-cols-3" aria-hidden data-testid="skeleton">
              {[0, 1, 2].map((i) => <div key={i} className="h-64 animate-pulse rounded-lg border border-line bg-s1" />)}
            </div>
          )
        )}
      </main>
    </div>
  );
}
