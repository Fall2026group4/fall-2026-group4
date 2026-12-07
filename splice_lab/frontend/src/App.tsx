import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import { Aborted, ApiError, generate, getHealth, predict, type GenEvent } from './lib/api';
import { pct, pp, small, tok } from './lib/format';
import { recorded } from './lib/recordings';
import type { Arch, Decoding, DecodingName, GenLength, Health, Metrics, ModelKey, Prediction, SaeInfo, SaeResult } from './lib/types';
import { ParagraphCard, Reference, SequenceTable, type GenRun } from './Paragraph';
import { ARCH, ARCHS, Dots, GREEDY, Label, Segmented, describe } from './shared';

const TABS: { key: ModelKey; label: string }[] = [
  { key: 'gpt2', label: 'GPT-2 Small' },
  { key: 'gemma', label: 'Gemma-2-2B' },
];

type Mode = 'token' | 'paragraph';
const MODES: { value: Mode; label: string }[] = [{ value: 'token', label: 'Next token' }, { value: 'paragraph', label: 'Full paragraph' }];
const DECODINGS: { value: DecodingName; label: string }[] = [{ value: 'greedy', label: 'Greedy' }, { value: 'sample', label: 'Sampled' }];
const LENGTHS: { value: GenLength; label: string }[] = [{ value: 64, label: '64' }, { value: 128, label: '128' }, { value: 256, label: '256' }];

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
  // Paragraph mode
  const [mode, setMode] = useState<Mode>('token');
  const [length, setLength] = useState<GenLength>(128);
  const [decName, setDecName] = useState<DecodingName | null>(null);   // null = the default chosen by the decoding study
  const [seed, setSeed] = useState(0);
  const [gens, setGens] = useState<Partial<Record<ModelKey, GenRun>>>({});
  const [genBusy, setGenBusy] = useState(false);
  const genCtrl = useRef<AbortController | null>(null);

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
  const genReady = ready && !!health?.generation?.verified;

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

  /** Live paragraph generation, streamed into the cards; a recorded output only if live generation fails. */
  const runGenerate = useCallback(async (m: ModelKey, t: string, n: GenLength, dec: Decoding, live: boolean) => {
    if (!t.trim()) { setError('Type a prompt first.'); return; }
    genCtrl.current?.abort();
    setError(null);
    setSubmitted(t);
    const rec = recorded(m, t, n);
    const showRecording = () => {
      if (!rec) return false;
      const texts = Object.fromEntries(Object.entries(rec.streams).map(([k, v]) => [k, v!.text]));
      setGens((g) => ({ ...g, [m]: { text: t.trimEnd(), maxNew: n, decoding: GREEDY, start: null, texts, steps: rec.budget, done: rec, recorded: true, stopped: false } }));
      return true;
    };
    if (!live) { showRecording(); return; }
    const ctrl = new AbortController();
    genCtrl.current = ctrl;
    setGenBusy(true);
    setGens((g) => ({ ...g, [m]: { text: t.trimEnd(), maxNew: n, decoding: dec, start: null, texts: {}, steps: 0, done: null, recorded: false, stopped: false } }));
    const apply = (e: GenEvent) => setGens((g) => {
      const cur = g[m];
      if (!cur || ctrl.signal.aborted) return g;
      if (e.kind === 'start') return { ...g, [m]: { ...cur, start: e.data } };
      if (e.kind === 'done') return { ...g, [m]: { ...cur, done: e.data, texts: Object.fromEntries(Object.entries(e.data.streams).map(([k, v]) => [k, v!.text])) } };
      const texts = { ...cur.texts };
      for (const [k, d] of Object.entries(e.data.deltas)) {
        const name = k as keyof typeof texts;
        texts[name] = (texts[name] ?? '').slice(0, d!.at) + d!.text;
      }
      return { ...g, [m]: { ...cur, texts, steps: e.data.i + 1 } };
    });
    try {
      await generate(m, t, n, dec, apply, ctrl.signal);
    } catch (e) {
      if (e instanceof Aborted) {
        setGens((g) => (g[m] ? { ...g, [m]: { ...g[m]!, stopped: true } } : g));
      } else if (!showRecording()) {
        setError(e instanceof ApiError ? e.message : 'Something went wrong. Please try again.');
      } else {
        setError(`${e instanceof ApiError ? e.message : 'Live generation failed.'} Showing a recorded output instead.`);
      }
    } finally {
      if (genCtrl.current === ctrl) { genCtrl.current = null; setGenBusy(false); }
    }
  }, []);

  // A tab or mode switch stops a running generation.
  useEffect(() => () => genCtrl.current?.abort(), [model, mode]);

  // First prediction as soon as the model is ready; on a tab switch, rerun the last submitted prompt on the new model.
  useEffect(() => {
    if (!ready || mode !== 'token') return;
    const target = submitted ?? text;
    if (runs[model]?.text !== target) run(model, target);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, model, mode]);

  const presets = health?.generation?.presets;
  const decEff: DecodingName = decName ?? (presets?.sample ? 'sample' : 'greedy');
  const decoding: Decoding = useMemo(() => {
    const p = presets?.[decEff] ?? { ...GREEDY, label: 'Greedy' };
    const { label: _label, ...d } = p;
    return { ...d, seed: d.method === 'sample' ? seed : 0 };
  }, [presets, decEff, seed]);
  const newSample = () => {
    const next = seed + 1;
    setSeed(next);
    if (genReady && !genBusy) runGenerate(model, text, length, { ...decoding, seed: next }, true);
  };
  const canRecord = !genReady && !!recorded(model, text, length);
  const submit = () => {
    if (mode === 'token') { if (ready && !busy) run(model, text); return; }
    if (genBusy) { genCtrl.current?.abort(); return; }
    if (genReady || canRecord) runGenerate(model, text, length, decoding, genReady);
  };
  const pick = (s: string) => {
    setText(s);
    if (mode === 'token') { if (ready && !busy) run(model, s); return; }
    if (!genBusy && (genReady || recorded(model, s, length))) runGenerate(model, s, length, decoding, genReady);
  };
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
  const g = gens[model];
  const gStale = !!g && !genBusy && (g.text !== text.trimEnd() || g.maxNew !== length || (!g.recorded && JSON.stringify(g.decoding) !== JSON.stringify(decoding)));
  const baseStatus = offline
    ? 'Inference server unavailable'
    : !health ? 'Connecting…'
    : !health.verified ? 'Inference is not verified for this code'
    : info?.status === 'loading' ? `Loading ${info.label}…`
    : info?.status === 'error' ? `${info.label} is unavailable`
    : loadingOther ? `Loading ${loadingOther.label}…`
    : null;
  const status = mode === 'token' ? baseStatus
    : baseStatus ? (canRecord ? `${baseStatus} · recorded output available` : baseStatus)
    : health && !health.generation?.verified ? 'Generation is not verified for this code'
    : null;
  const genStatus = () => {
    if (!g || gStale) return 'Enter to generate · Shift+Enter for a new line';
    if (g.recorded) return 'Recorded output (not live, greedy)';
    const budget = g.done?.budget ?? g.start?.budget;
    const cut = (g.done ?? g.start)?.context_cut ? ' · context limit' : '';
    if (genBusy) return budget ? `Generating ${g.steps} / ${budget}${cut}` : 'Starting…';
    if (g.stopped) return `Stopped after ${g.steps} tokens`;
    if (g.done) return `${g.done.budget}${cut ? ` of ${g.done.requested}` : ''} new tokens${cut} · ${((g.done.timing.prefill_ms + g.done.timing.decode_ms) / 1000).toFixed(1)} s`;
    return '';
  };
  // Full explanation of a context cut (shown on hover; the status line itself stays short).
  const cutTitle = mode === 'paragraph' && (g?.done ?? g?.start)?.context_cut
    ? `${info?.label} works within ${health?.generation?.limits[model]} tokens (prompt + generated), the context its SAEs were trained on.`
    : undefined;
  const avail = Object.fromEntries(ARCHS.map((a) => [a, !!info?.saes?.find((s) => s.arch === a)?.available || !!g?.done?.streams[a]])) as Record<Arch, boolean>;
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
            <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-2 px-2">
              <Segmented label="Mode" value={mode} options={MODES} onChange={setMode} testid="mode" />
              {mode === 'paragraph' && <Segmented label="New tokens" value={length} options={LENGTHS} onChange={setLength} testid="length" />}
              {mode === 'paragraph' && presets?.sample && (
                <div className="flex items-center gap-1.5">
                  <span title={`Greedy: always the most likely token (deterministic). Sampled: ${describe(presets.sample)}, chosen by the decoding study; every model uses the same random numbers.`}>
                    <Segmented label="Decoding" value={decEff} options={DECODINGS} onChange={(v) => setDecName(v)} testid="decoding" />
                  </span>
                  {decEff === 'sample' && (
                    <button
                      type="button"
                      onClick={newSample}
                      disabled={genBusy}
                      title="Draw a new sample: a new seed, the same random numbers for every model"
                      className="rounded-lg border border-line px-2 py-0.5 text-xs text-mute transition-colors hover:text-fg disabled:opacity-40"
                      data-testid="seed"
                    >
                      Seed {seed} ↻
                    </button>
                  )}
                </div>
              )}
              <p className={`min-w-0 truncate text-xs text-faint ${mode === 'paragraph' ? 'order-last basis-full' : 'flex-1'}`} data-testid="status" aria-live="polite" title={cutTitle}>
                {mode === 'token'
                  ? status ?? (r && !stale ? `${r.n_tokens} token${r.n_tokens === 1 ? '' : 's'} · ${Math.round(r.elapsed_ms)} ms` : 'Enter to predict · Shift+Enter for a new line')
                  : status ?? genStatus()}
              </p>
              <button
                type="submit"
                disabled={mode === 'token' ? !ready || busy : !(genReady || canRecord || genBusy)}
                data-testid="predict"
                className="ml-auto flex h-9 min-w-[6.5rem] items-center justify-center gap-2 rounded-lg bg-sae px-4 text-sm font-semibold text-bg transition-opacity disabled:opacity-40"
              >
                {mode === 'token' ? (busy ? <Dots /> : 'Predict') : genBusy ? 'Stop' : 'Generate'}
              </button>
            </div>
          </form>

          <div className="mt-3 flex flex-wrap gap-2" aria-label="Suggested prompts">
            {SUGGESTIONS.map((s) => (
              <button
                key={s}
                type="button"
                data-testid="suggestion"
                onClick={() => pick(s)}
                className="max-w-full truncate rounded-full border border-line px-3 py-1 text-xs text-mute transition-colors hover:border-line2 hover:text-fg"
              >
                {s}
              </button>
            ))}
          </div>

          {error && <p role="alert" className="mt-4 text-sm text-bad" data-testid="error">{error}</p>}
        </div>

        {mode === 'paragraph' ? (
          g ? (
            <div className={`mt-8 grid gap-4 transition-opacity duration-200 ${gStale ? 'opacity-50' : ''}`} data-testid="gen-results" aria-busy={genBusy}>
              <Reference run={g} streaming={genBusy} />
              <div className="grid gap-4 md:grid-cols-3">
                {ARCHS.map((a) => <ParagraphCard key={a} arch={a} available={avail[a]} model={label} run={g} streaming={genBusy} />)}
              </div>
              <SequenceTable run={g} available={avail} saes={info?.saes ?? null} />
            </div>
          ) : null
        ) : r ? (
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
