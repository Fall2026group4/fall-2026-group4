import { useState, type KeyboardEvent } from 'react';
import { MODELS, pct, pp, tok } from './lib/data';
import type { Demo, Example, TokenP } from './lib/types';

const ARCH = { topk: 'TopK', jumprelu: 'JumpReLU' } as const;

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
              <span className={`block h-2 rounded-full ${sae ? 'bg-sae' : 'bg-orig'}`} style={{ width: `${Math.max(100 * t.p, 0.5)}%` }} />
            </span>
            <span className="num text-right text-xs text-mute">{pct(t.p)}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** Every token from either list: probability without (white) and with (green) the SAE, and the change. */
function Shift({ e }: { e: Example }) {
  return (
    <section aria-label="Change" data-testid="shift" className="min-w-0 rounded-lg border border-line bg-s1 p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-sm text-mute">Change</h2>
        <p className="flex gap-4 text-xs text-faint" aria-hidden>
          <span className="flex items-center gap-1.5"><span className="h-1.5 w-4 rounded-full bg-orig" />without</span>
          <span className="flex items-center gap-1.5"><span className="h-1.5 w-4 rounded-full bg-sae" />with SAE</span>
        </p>
      </div>
      <ul className="mt-4 grid gap-3">
        {e.union.map((t) => (
          <li key={t.token} data-testid="shift-row" className="grid grid-cols-[minmax(0,7rem)_1fr_4rem] items-center gap-3 text-sm">
            <span className="truncate font-mono text-mute">{tok(t.token)}</span>
            <span className="grid gap-1" title={`${pct(t.p_without)} → ${pct(t.p_with)}`}>
              <span className="h-1.5 rounded-full bg-s2"><span className="block h-1.5 rounded-full bg-orig" style={{ width: `${Math.max(100 * t.p_without, 0.5)}%` }} /></span>
              <span className="h-1.5 rounded-full bg-s2"><span className="block h-1.5 rounded-full bg-sae" style={{ width: `${Math.max(100 * t.p_with, 0.5)}%` }} /></span>
            </span>
            <span className="num text-right text-xs text-fg">{pp(t.p_with - t.p_without)}</span>
          </li>
        ))}
      </ul>
      <p className="mt-3 text-right text-xs text-faint">percentage points</p>
    </section>
  );
}

function Prompts({ demo, index, onSelect }: { demo: Demo; index: number; onSelect: (i: number) => void }) {
  return (
    <nav aria-label="Prompts" className="min-w-0">
      <ul className="-mx-6 flex gap-2 overflow-x-auto px-6 pb-2 lg:mx-0 lg:flex-col lg:gap-1 lg:overflow-visible lg:px-0 lg:pb-0">
        {demo.examples.map((e, i) => (
          <li key={e.prompt} className="w-60 shrink-0 lg:w-auto lg:min-w-0">
            <button
              type="button"
              aria-pressed={i === index}
              data-testid="prompt"
              onClick={() => onSelect(i)}
              title={e.same_top_token ? 'Same top prediction' : 'Top prediction changed'}
              className={`relative flex w-full min-w-0 items-center gap-2.5 rounded px-3 py-2 text-left text-sm transition-colors ${
                i === index ? 'bg-s2 text-fg' : 'bg-s1 text-mute hover:bg-s2 hover:text-fg lg:bg-transparent lg:hover:bg-s1'
              }`}
            >
              <span className={`h-2 w-2 shrink-0 rounded-full ${e.same_top_token ? 'bg-good' : 'bg-bad'}`} aria-hidden />
              <span className="truncate">{e.prompt}</span>
              <span className="sr-only">{e.same_top_token ? '(same prediction)' : '(prediction changed)'}</span>
            </button>
          </li>
        ))}
      </ul>
      <p className="mt-4 flex gap-4 px-3 text-xs text-faint" aria-hidden>
        <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-good" />same</span>
        <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-bad" />changed</span>
      </p>
    </nav>
  );
}

export function App() {
  const [m, setM] = useState(0);
  const [index, setIndex] = useState(0);
  const { demo } = MODELS[m];
  const e = demo.examples[index];
  const s = demo.sae;

  const onTabKey = (ev: KeyboardEvent) => {
    if (ev.key !== 'ArrowRight' && ev.key !== 'ArrowLeft') return;
    const next = (m + (ev.key === 'ArrowRight' ? 1 : MODELS.length - 1)) % MODELS.length;
    setM(next);
    document.getElementById(`tab-${MODELS[next].key}`)?.focus();
  };

  return (
    <div className="mx-auto max-w-page px-6 pb-16">
      <header className="flex flex-wrap items-center justify-between gap-4 py-6">
        <h1 className="font-semibold">SAE Faithfulness</h1>
        <div role="tablist" aria-label="Model" className="flex rounded-lg border border-line bg-s1 p-1" onKeyDown={onTabKey}>
          {MODELS.map((x, i) => (
            <button
              key={x.key}
              id={`tab-${x.key}`}
              role="tab"
              type="button"
              aria-selected={i === m}
              aria-controls="demo"
              tabIndex={i === m ? 0 : -1}
              onClick={() => setM(i)}
              className={`rounded px-4 py-1.5 text-sm transition-colors ${i === m ? 'bg-s2 text-fg' : 'text-mute hover:text-fg'}`}
            >
              {x.label}
            </button>
          ))}
        </div>
      </header>

      <main id="demo" role="tabpanel" aria-labelledby={`tab-${MODELS[m].key}`}>
        <p className="text-sm text-faint" data-testid="summary">
          {ARCH[s.architecture]} SAE at layer {s.layer}, {s.width.toLocaleString('en-US')} features · keeps the top prediction on{' '}
          <span className="num text-mute">{pct(demo.reference.top1_agreement)}</span> of{' '}
          {demo.reference.n_predictions.toLocaleString('en-US')} held-out tokens
        </p>

        <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-[300px_minmax(0,1fr)]">
          <Prompts demo={demo} index={index} onSelect={setIndex} />
          <div className="min-w-0">
            <p className="text-2xl" data-testid="prompt-text">
              {e.prompt} <span className="text-faint">…</span>
            </p>
            <div className="mt-6 grid gap-4 sm:grid-cols-2">
              <Panel title="Without SAE" tokens={e.without_sae} sae={false} />
              <Panel title="With SAE" tokens={e.with_sae} sae />
            </div>
            <div className="mt-4"><Shift e={e} /></div>
          </div>
        </div>
      </main>
    </div>
  );
}
