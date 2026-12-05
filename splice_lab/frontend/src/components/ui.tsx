// Splice Lab design-system primitives (Phase 3). Every component here is used by at least two sections.
import type { ReactNode } from 'react';
import { EVIDENCE, fmt } from '../lib/format';
import type { Evidence, Mode, V } from '../lib/types';

/** Evidence label. Confirmed results are filled; everything weaker is outlined, and weaker still is dashed. */
export function EvidenceChip({ ev }: { ev: Evidence }) {
  const style: Record<Evidence, string> = {
    'confirmed test': 'bg-fg text-bg border-fg',
    test: 'border-fg text-fg',
    validation: 'border-line2 text-mute',
    descriptive: 'border-dashed border-line2 text-faint',
    exploratory: 'border-dashed border-line2 text-faint',
    inconclusive: 'border-warn text-warn',
  };
  return (
    <span title={EVIDENCE[ev].title} className={`inline-block whitespace-nowrap rounded-full border px-2 py-px font-mono text-[11.5px] uppercase tracking-wider ${style[ev]}`}>
      {EVIDENCE[ev].label}
    </span>
  );
}

const MODE: Record<Mode, { label: string; cls: string; title: string }> = {
  live: { label: 'Live', cls: 'border-sae text-sae', title: 'Computed now by the verified GPT-2 backend' },
  recorded: { label: 'Recorded', cls: 'border-rand text-rand', title: 'Saved output of the same verified backend (fallback)' },
  offline: { label: 'Offline', cls: 'border-bad text-bad', title: 'Backend unreachable and no recording for this choice' },
  connecting: { label: 'Connecting', cls: 'border-line2 text-mute', title: 'Contacting the backend' },
};

/** Where a number comes from: LIVE / RECORDED / PRECOMPUTED. */
export function SourceChip({ mode }: { mode: Mode | 'precomputed' }) {
  const m = mode === 'precomputed'
    ? { label: 'Precomputed', cls: 'border-line2 text-mute', title: 'Verified research result read from a committed result file' }
    : MODE[mode];
  return (
    <span title={m.title} className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-px font-mono text-[11.5px] uppercase tracking-wider ${m.cls}`}>
      {mode === 'live' && <span aria-hidden className="h-1.5 w-1.5 rounded-full bg-sae" />}
      {m.label}
    </span>
  );
}

/** A verified research value with its seed sd; missing values say so instead of showing a blank. */
export function Num({ x, digits = 3, sd = true, missing = 'Not measured' }: { x?: V | null; digits?: number; sd?: boolean; missing?: string }) {
  if (!x) return <span className="text-sm text-faint">{missing}</span>;
  return (
    <span className="num" title={`${EVIDENCE[x.ev].label} · ${x.src}`}>
      {fmt(x.v, digits)}
      {sd && x.sd !== null && x.sd !== undefined ? <span className="text-faint"> ±{x.sd < 10 ** -digits ? `<${(10 ** -digits).toFixed(digits)}` : x.sd.toFixed(digits)}</span> : null}
    </span>
  );
}

export function Section({ id, index, title, lead, children, aside }: { id: string; index: string; title: string; lead?: ReactNode; children: ReactNode; aside?: ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-h`} className="scroll-mt-20 border-t border-line py-16">
      <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-prose">
          <p className="eyebrow mb-2">{index}</p>
          <h2 id={`${id}-h`} className="text-2xl font-semibold">{title}</h2>
          {lead ? <div className="mt-3 text-mute">{lead}</div> : null}
        </div>
        {aside}
      </div>
      {children}
    </section>
  );
}

export interface Opt<T> { value: T; label: string; disabled?: boolean; hint?: string }

export function Segmented<T extends string | number>({ label, options, value, onChange }: { label: string; options: Opt<T>[]; value: T; onChange: (v: T) => void }) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded border border-line2 p-0.5">
      {options.map((o) => {
        const on = o.value === value;
        return (
          <button
            key={String(o.value)}
            type="button"
            role="radio"
            aria-checked={on}
            disabled={o.disabled}
            title={o.hint}
            onClick={() => onChange(o.value)}
            className={`rounded-sm px-3 py-1 text-sm transition-colors ${on ? 'bg-fg text-bg' : 'text-mute hover:text-fg'} disabled:cursor-not-allowed disabled:opacity-35`}
          >
            {o.label}
          </button>
        );
      })}
    </div>
  );
}

export function Select<T extends string>({ label, options, value, onChange }: { label: string; options: Opt<T>[]; value: T; onChange: (v: T) => void }) {
  return (
    <label className="grid gap-1">
      <span className="eyebrow">{label}</span>
      <select className="field py-1.5 text-sm" value={value} onChange={(e) => onChange(e.target.value as T)}>
        {options.map((o) => (
          <option key={o.value} value={o.value} disabled={o.disabled}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

/** Key for the three arms. Used by the Splice Lab and by the methods comparison. */
export function ArmKey({ arm }: { arm: 'orig' | 'sae' | 'rand' | 'ident' }) {
  const m = { orig: ['bg-orig', 'Original GPT-2'], sae: ['bg-sae', 'SAE reconstruction spliced in'], rand: ['bg-rand', 'Random error of equal size'], ident: ['bg-ident', 'Identity (control)'] }[arm];
  return (
    <span className="inline-flex items-center gap-2 text-sm text-mute">
      <span aria-hidden className={`h-2.5 w-2.5 rounded-sm ${m[0]}`} />
      {m[1]}
    </span>
  );
}

export function Src({ path }: { path: string }) {
  return <span className="break-all font-mono text-xs text-faint">{path}</span>;
}

export function Callout({ children, tone = 'mute' }: { children: ReactNode; tone?: 'mute' | 'warn' | 'bad' }) {
  const c = { mute: 'border-line2', warn: 'border-warn', bad: 'border-bad' }[tone];
  return <div className={`border-l-2 ${c} pl-4 text-sm text-mute`}>{children}</div>;
}
