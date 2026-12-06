import type { ReactNode } from 'react';
import { fmt } from '../lib/format';
import type { V } from '../lib/types';

export function Section({ id, title, children }: { id: string; title: string; children: ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-h`} className="scroll-mt-16 border-t border-line py-14">
      <h2 id={`${id}-h`} className="mb-6 text-2xl font-semibold">{title}</h2>
      {children}
    </section>
  );
}

/** A verified research value (mean over seeds, ± sd when available). Hover shows the source file. */
export function Num({ x, digits = 3, sd = true }: { x?: V | null; digits?: number; sd?: boolean }) {
  if (!x) return <span className="text-faint">not measured</span>;
  return (
    <span className="num" title={`${x.ev} · ${x.src}`}>
      {fmt(x.v, digits)}
      {sd && x.sd != null ? <span className="text-faint"> ± {x.sd < 10 ** -digits ? `<${(10 ** -digits).toFixed(digits)}` : x.sd.toFixed(digits)}</span> : null}
    </span>
  );
}
