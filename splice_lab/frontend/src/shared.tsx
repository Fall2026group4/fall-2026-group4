import type { ReactNode } from 'react';
import type { Arch, Decoding } from './lib/types';

export const GREEDY: Decoding = { method: 'greedy', temperature: 1, top_k: 0, top_p: 1, repetition_penalty: 1, seed: 0 };

/** Plain-language decoding settings, e.g. "top-p 0.9, temperature 0.7, repetition penalty 1.2". */
export function describe(d: Decoding) {
  const parts = d.method === 'greedy' ? ['greedy'] : [];
  if (d.method === 'sample') {
    if (d.top_k > 0) parts.push(`top-k ${d.top_k}`);
    if (d.top_p < 1) parts.push(`top-p ${d.top_p}`);
    if (d.temperature !== 1) parts.push(`temperature ${d.temperature}`);
    if (!parts.length) parts.push('full distribution');
  }
  if (d.repetition_penalty !== 1) parts.push(`repetition penalty ${d.repetition_penalty}`);
  return parts.join(', ');
}

/** Architecture identity: label and accent colours, used by both modes. */
export const ARCH: Record<Arch, { label: string; text: string; bar: string; border: string }> = {
  relu: { label: 'ReLU SAE', text: 'text-relu', bar: 'bg-relu', border: 'border-relu/40' },
  topk: { label: 'TopK SAE', text: 'text-topk', bar: 'bg-topk', border: 'border-topk/40' },
  jumprelu: { label: 'JumpReLU SAE', text: 'text-jump', bar: 'bg-jump', border: 'border-jump/40' },
};
export const ARCHS: Arch[] = ['relu', 'topk', 'jumprelu'];

/** A table label with a hover/focus tooltip. */
export function Label({ children, tip, id }: { children: ReactNode; tip: string; id: string }) {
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

export function Dots() {
  return (
    <span className="inline-flex gap-1" aria-hidden>
      {[0, 1, 2].map((i) => <span key={i} className="h-1.5 w-1.5 animate-pulse rounded-full bg-current" style={{ animationDelay: `${i * 150}ms` }} />)}
    </span>
  );
}

/** Compact segmented control (same look as the model tabs, smaller). */
export function Segmented<T extends string | number>({ label, value, options, onChange, testid }: {
  label: string; value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; testid: string;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="flex shrink-0 rounded-lg border border-line p-0.5" data-testid={testid}>
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          onClick={() => onChange(o.value)}
          className={`rounded px-2.5 py-0.5 text-xs transition-colors ${o.value === value ? 'bg-s2 text-fg' : 'text-mute hover:text-fg'}`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
