// §4 Training methods: what each improved, what it did not change and what got worse (verified), plus a live A/B splice.
import { useMemo, useState } from 'react';
import { Callout, EvidenceChip, Section, Segmented, SourceChip, Src } from '../components/ui';
import { ARCH, fmt, OUTCOME, pct } from '../lib/format';
import { useApp } from '../lib/state';
import type { Arch, Method, MethodRow, Outcome } from '../lib/types';
import { useSplice } from '../lib/useSplice';
import { sid } from './SpliceLab';

const ORDER: Outcome[] = ['improved', 'no_clear_change', 'regressed', 'not_creditable'];

function RowLine({ r }: { r: MethodRow }) {
  const o = OUTCOME[r.outcome];
  return (
    <li className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 border-b border-line py-2.5 sm:grid-cols-[minmax(12rem,1fr)_9rem_auto]" title={r.src}>
      <span>
        <span className="text-fg">{r.metric}</span>{' '}
        <span className="text-sm text-faint">
          L{r.layer} · {ARCH[r.architecture]} · {r.higher_is_better ? 'higher' : 'lower'} is better
          {r.compared_with ? ` · vs ${r.compared_with}` : ''}
        </span>
        {r.note && <span className="mt-1 block text-xs text-warn">{r.note}</span>}
      </span>
      <span className="num text-sm">
        {fmt(r.before, 4)} → <span className={o.cls}>{fmt(r.after, 4)}</span>
      </span>
      <span className="col-span-2 sm:col-span-1">
        <EvidenceChip ev={r.ev} />
      </span>
    </li>
  );
}

function LiveAB({ m }: { m: Method }) {
  const { prompt, catalog, mode, fallback } = useApp();
  const layers = m.layers;
  const [layer, setLayer] = useState(layers[layers.length - 1]);
  const archs = useMemo(
    () =>
      (['relu', 'topk', 'jumprelu'] as Arch[]).filter((a) =>
        [m.serves.before, m.serves.after].every((meth) => {
          const id = sid(layer, meth, a, 42);
          return catalog?.entries.some((e) => e.sae_id === id) && (mode !== 'recorded' || fallback?.sae_ids.includes(id));
        }),
      ),
    [catalog, layer, m, mode, fallback],
  );
  const [archPick, setArch] = useState<Arch>('topk');
  const arch = archs.includes(archPick) ? archPick : archs[0];
  const [run, setRun] = useState(0);
  const before = sid(layer, m.serves.before, arch, 42);
  const after = sid(layer, m.serves.after, arch, 42);
  const a = useSplice(prompt, run ? before : null, 'all_non_bos', run);
  const b = useSplice(prompt, run ? after : null, 'all_non_bos', run);
  const label = (x: string) => catalog?.methods[x]?.label ?? x;

  return (
    <div className="card p-5">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="eyebrow mb-1">Try it on your prompt</p>
          <p className="text-sm text-mute">
            {label(m.serves.before)} → {label(m.serves.after)}, seed 42, same prompt as the Splice Lab.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <Segmented label="Layer" value={layer} onChange={setLayer} options={layers.map((l) => ({ value: l, label: `L${l}` }))} />
          {archs.length > 1 && <Segmented label="Architecture" value={arch} onChange={setArch} options={archs.map((x) => ({ value: x, label: ARCH[x] }))} />}
          <button type="button" className="btn border-sae text-sae" onClick={() => setRun((n) => n + 1)} disabled={mode === 'connecting' || mode === 'offline'}>
            Compare
          </button>
        </div>
      </div>
      {run > 0 && (
        <div className="mt-4 grid gap-3 sm:grid-cols-2" aria-live="polite">
          {[
            [before, a],
            [after, b],
          ].map(([id, st]) => {
            const s = st as ReturnType<typeof useSplice>;
            return (
              <div key={id as string} className="rounded border border-line p-4">
                <p className="num mb-2 text-xs text-faint">{id as string}</p>
                {s.status === 'loading' && <p className="text-sm text-mute">running…</p>}
                {s.status === 'error' && <p className="text-sm text-bad">{s.message}</p>}
                {s.status === 'done' && (
                  <>
                    <p className="num text-lg">
                      KL <span className="text-sae">{fmt(s.data.prompt.sae.kl_mean, 4)}</span>
                      <span className="text-sm text-mute"> · ΔCE {fmt(s.data.prompt.sae.delta_ce, 4)} · top-1 {pct(s.data.prompt.sae.top1_agreement)}</span>
                    </p>
                    <p className="mt-1 flex items-center gap-2 text-sm text-mute">
                      next token “{s.data.final.argmax_token.sae}” · EV here {fmt(s.data.site.explained_variance)} <SourceChip mode={s.source} />
                    </p>
                  </>
                )}
              </div>
            );
          })}
          <p className="text-xs text-faint sm:col-span-2">One prompt is a single noisy sample. The verified rows below are the evidence; this is a demonstration of the same comparison.</p>
        </div>
      )}
    </div>
  );
}

export function Methods() {
  const { research } = useApp();
  const [id, setId] = useState('scaled');
  if (!research) return null;
  const m = research.methods.find((x) => x.id === id) ?? research.methods[0];
  const groups = ORDER.map((o) => ({ o, rows: m.rows.filter((r) => r.outcome === o) })).filter((g) => g.rows.length);
  const srcs = [...new Set(m.rows.map((r) => r.src))];

  return (
    <Section
      id="methods"
      index="04 · Training better SAEs"
      title="What each training method fixed, and what it did not"
      lead={<p>Four ways of training the SAE differently. Each row is a pre-registered paired comparison over three seeds; the evidence label says how strong it is.</p>}
      aside={<SourceChip mode="precomputed" />}
    >
      <div role="tablist" aria-label="Training method" className="mb-6 flex flex-wrap gap-2">
        {research.methods.map((x) => (
          <button key={x.id} role="tab" aria-selected={x.id === m.id} type="button" onClick={() => setId(x.id)} className={`btn ${x.id === m.id ? 'border-fg bg-fg text-bg hover:bg-fg' : ''}`}>
            {x.name}
          </button>
        ))}
      </div>
      <div className="grid gap-6 lg:grid-cols-[1fr_1.5fr]">
        <div className="grid content-start gap-5">
          <div>
            <h3 className="text-xl font-semibold">{m.name}</h3>
            <p className="mt-2 text-mute">{m.what}</p>
            {m.summary_key && <p className="mt-3">{m.summary_key}</p>}
          </div>
          {m.pre_registered_verdicts && <Verdicts m={m} />}
          {m.excluded && m.excluded.length > 0 && (
            <Callout tone="warn">
              Not creditable and not served: {m.excluded.join(', ')}. These SAEs failed the pre-registered sparsity guard (L0 within 5 % of the
              base), so their numbers are shown but cannot count as improvements.
            </Callout>
          )}
          <LiveAB key={m.id} m={m} />
        </div>
        <div className="grid content-start gap-6">
          {groups.map(({ o, rows }) => (
            <div key={o}>
              <h4 className={`flex items-center gap-2 font-semibold ${OUTCOME[o].cls}`}>
                <span aria-hidden className="num">{OUTCOME[o].glyph}</span>
                {OUTCOME[o].label}
                <span className="num text-sm font-normal text-faint">{rows.length}</span>
              </h4>
              <ul className="mt-1">
                {rows.map((r, i) => (
                  <RowLine key={i} r={r} />
                ))}
              </ul>
            </div>
          ))}
          {m.rule && <p className="text-xs text-faint">{m.rule}</p>}
          <p className="text-xs text-faint">
            Sources: {srcs.map((s) => <Src key={s} path={s + ' '} />)}
          </p>
        </div>
      </div>
    </Section>
  );
}

function Verdicts({ m }: { m: Method }) {
  const v = m.pre_registered_verdicts ?? [];
  const field = m.id === 'method_a' ? 'truth' : 'behaviour';
  const count = (key: 'truth' | 'behaviour', s: string) => v.filter((x) => (x[key] ?? '').startsWith(s)).length;
  return (
    <div className="rounded border border-line p-4 text-sm">
      <p className="eyebrow mb-2">Pre-registered verdicts · {v.length} cells (layers 3, 8, 9 × 3 architectures)</p>
      <p>
        Truth: <span className="text-good">{count('truth', 'PRELIMINARY IMPROVEMENT')} improved</span>,{' '}
        <span className="text-mute">{count('truth', 'NO IMPROVEMENT')} no improvement</span>,{' '}
        <span className="text-bad">{count('truth', 'REGRESSION')} regressed</span>,{' '}
        <span className="text-warn">{count('truth', 'NOT CREDITABLE')} not creditable</span>
      </p>
      {field === 'behaviour' && (
        <p className="mt-1">
          Behaviour: <span className="text-good">{count('behaviour', 'PRELIMINARY IMPROVEMENT')} improved</span>,{' '}
          <span className="text-warn">{count('behaviour', 'NOT CREDITABLE')} not creditable</span>
        </p>
      )}
      <p className="mt-2 flex items-center gap-2 text-faint">
        <EvidenceChip ev="validation" /> “Improved” here means a preliminary validation improvement, not a confirmed result.
      </p>
    </div>
  );
}
