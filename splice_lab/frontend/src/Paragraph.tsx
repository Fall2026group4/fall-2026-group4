import type { ReactNode } from 'react';
import { pct, small } from './lib/format';
import type { Arch, Decoding, GenStart, Generation, SaeInfo, Stop, StreamName, StreamResult, TeacherForced } from './lib/types';
import { ARCH, ARCHS, Label, describe } from './shared';

/** One paragraph run as the page holds it: streamed texts, then the final payload. */
export type GenRun = {
  text: string;                                           // the prompt
  maxNew: number;
  decoding: Decoding;                                     // identical for every stream
  start: GenStart | null;
  texts: Partial<Record<StreamName, string>>;
  steps: number;
  done: Generation | null;
  recorded: boolean;                                      // a recorded output, not live
  stopped: boolean;                                       // the visitor pressed Stop
};

const stopLabel = (n: number, stop: Stop) =>
  stop === 'eos' ? `${n} tokens · end of text` : stop === 'context_limit' ? `${n} tokens · context limit` : `${n} tokens`;

/** Length of the common character prefix of two strings. */
function common(a: string, b: string) {
  let k = 0;
  while (k < a.length && k < b.length && a[k] === b[k]) k += 1;
  return k;
}

function Caret() {
  return <span aria-hidden className="ml-0.5 inline-block h-[1em] w-[0.45em] translate-y-[3px] animate-pulse bg-mute" />;
}

/** The original model's paragraph: the reference every card is compared with. */
export function Reference({ run, streaming }: { run: GenRun; streaming: boolean }) {
  const text = run.texts.original ?? '';
  const res = run.done?.streams.original;
  return (
    <section aria-label="Original model" className="min-w-0 rounded-lg border border-line bg-s1 p-5" data-testid="reference">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="text-sm text-mute">Original model</h2>
        <p className="text-xs text-faint" data-testid="reference-meta">
          {run.recorded && <span className="mr-3 text-warn" data-testid="recorded">Recorded output (not live, greedy)</span>}
          {res ? stopLabel(res.n_generated, res.stop) : streaming ? `${run.steps} tokens…` : run.stopped ? 'Stopped' : ''}
          {res?.repeated_4gram_rate != null && <> · repeated 4-grams {pct(res.repeated_4gram_rate, 0)}</>}
        </p>
      </div>
      <p className="mt-3 max-h-56 overflow-y-auto whitespace-pre-wrap break-words text-sm text-fg" data-testid="reference-text">
        <span className="text-faint">{run.text}</span>{text}{streaming && <Caret />}
      </p>
    </section>
  );
}

/** One SAE's paragraph in the existing card. Text equal to the original is muted; a bar marks the first difference. */
export function ParagraphCard({ arch, available, model, run, streaming }: {
  arch: Arch; available: boolean; model: string; run: GenRun; streaming: boolean;
}) {
  const a = ARCH[arch];
  if (!available) {
    return (
      <section aria-label={a.label} data-testid={`gen-panel-${arch}`} className="flex min-h-[15rem] min-w-0 flex-col rounded-lg border border-dashed border-line p-5">
        <h2 className="text-sm text-faint">{a.label}</h2>
        <p className="m-auto text-center text-sm text-faint" data-testid="unavailable">Not available for {model}</p>
      </section>
    );
  }
  const text = run.texts[arch] ?? '';
  const orig = run.texts.original ?? '';
  const k = common(text, orig);
  const diverged = k < text.length && k < orig.length;
  const res: StreamResult | undefined = run.done?.streams[arch];
  return (
    <section aria-label={a.label} data-testid={`gen-panel-${arch}`} className={`flex min-w-0 flex-col rounded-lg border bg-s1 p-5 ${a.border}`}>
      <div className="flex items-baseline justify-between gap-3">
        <h2 className={`text-sm ${a.text}`}>{a.label}</h2>
        <span className="truncate text-xs text-faint" data-testid="gen-meta">
          {res ? (res.identical_all ? 'Same as original' : res.identical_prefix === 0 ? 'Differs from the first token' : `Same for ${res.identical_prefix} token${res.identical_prefix === 1 ? '' : 's'}`) : ''}
        </span>
      </div>
      <p className="mt-3 max-h-[28rem] overflow-y-auto whitespace-pre-wrap break-words text-sm" data-testid="gen-text">
        <span className="text-faint">{run.text}</span>
        <span className="text-mute">{text.slice(0, k)}</span>
        {diverged && <span aria-label="differs from the original from here" className={`mx-px inline-block h-[1em] w-0.5 translate-y-[3px] ${a.bar}`} />}
        <span className="text-fg">{text.slice(k)}</span>
        {streaming && !res && <Caret />}
      </p>
      {res && <p className="mt-3 text-xs text-faint">{stopLabel(res.n_generated, res.stop)}</p>}
    </section>
  );
}

type Row = { id: string; label: string; tip: string; cell: (a: Arch) => ReactNode };

/** Sequence-level comparison: free-running and teacher-forced metrics, kept in separate groups. */
export function SequenceTable({ run, available, saes }: { run: GenRun; available: Record<Arch, boolean>; saes: SaeInfo[] | null }) {
  const d = run.done;
  const fr = (a: Arch, f: (s: StreamResult) => ReactNode) => { const s = d?.streams[a]; return s ? f(s) : '…'; };
  const tf = (a: Arch, f: (t: TeacherForced) => ReactNode) => { const t = d?.teacher_forced[a]; return t ? f(t) : '…'; };
  const groups: { id: string; title: string; tip: string; rows: Row[] }[] = [
    {
      id: 'free', title: 'Free-running', tip: 'Each model continues its own text from the same prompt with the same decoding settings and, when sampling, the same random numbers. Descriptive only: after the first difference the models condition on different text.',
      rows: [
        { id: 'prefix', label: 'Same as original', tip: 'Generated tokens identical to the original model’s before the first difference.',
          cell: (a) => fr(a, (s) => `${s.identical_prefix} / ${s.n_generated}`) },
        { id: 'rep', label: 'Repeated 4-grams ↓', tip: 'Share of 4-token sequences in the paragraph that already appeared earlier in it. Higher = more repetitive.',
          cell: (a) => fr(a, (s) => (s.repeated_4gram_rate == null ? '—' : pct(s.repeated_4gram_rate, 0))) },
      ],
    },
    {
      id: 'tf', title: 'Teacher-forced on the original paragraph', tip: 'Each SAE model reads the original model’s paragraph, so every model sees exactly the same prefixes. Averaged over the generated positions.',
      rows: [
        { id: 'kl', label: 'KL divergence ↓', tip: 'Mean KL(original ‖ SAE) of the next-token distribution per generated position, in nats. 0 = identical.',
          cell: (a) => tf(a, (t) => small(t.kl)) },
        { id: 'top1', label: 'Top-1 agreement ↑', tip: 'Share of positions where the SAE model’s most likely token equals the original model’s.',
          cell: (a) => tf(a, (t) => pct(t.top1_agreement)) },
        { id: 'nll', label: 'NLL increase ↓', tip: 'How much less likely the SAE model finds the original paragraph: mean extra negative log-likelihood, nats per token.',
          cell: (a) => tf(a, (t) => (t.nll_increase < 0 ? `−${small(-t.nll_increase)}` : small(t.nll_increase))) },
        { id: 'cos', label: 'Cosine similarity ↑', tip: 'Mean cosine between each activation (prompt and original paragraph) and its SAE reconstruction.',
          cell: (a) => tf(a, (t) => t.cosine.toFixed(3)) },
        { id: 'err', label: 'Normalized error ↓', tip: 'Reconstruction error of those activations: ‖x − x̂‖² / ‖x‖². 0 = perfect.',
          cell: (a) => tf(a, (t) => small(t.normalized_error)) },
        { id: 'l0', label: 'Active features (L0)', tip: 'Average number of SAE features active per token.',
          cell: (a) => tf(a, (t) => t.l0.toFixed(1)) },
      ],
    },
  ];
  const info = (a: Arch) => saes?.find((s) => s.arch === a);
  return (
    <section aria-label="Sequence comparison" className="min-w-0 rounded-lg border border-line bg-s1 p-5" data-testid="seq-comparison">
      <table className="w-full table-fixed border-collapse text-xs sm:text-sm">
        <thead>
          <tr className="text-left text-xs text-faint">
            <th className="w-[34%] py-2 pr-2 font-normal sm:pr-4" />
            {ARCHS.map((a) => <th key={a} className={`py-2 pr-1 text-right font-normal sm:pr-4 ${ARCH[a].text}`}>{ARCH[a].label.replace(' SAE', '')}</th>)}
          </tr>
        </thead>
        {groups.map((g) => (
          <tbody key={g.id} data-testid={`group-${g.id}`}>
            <tr className="border-t border-line">
              <th colSpan={4} className="pb-1 pt-4 text-left text-xs font-normal text-faint">
                <Label id={`g-${g.id}`} tip={g.tip}>{g.title}</Label>
              </th>
            </tr>
            {g.rows.map((row) => (
              <tr key={row.id} className="border-t border-line" data-testid={`seq-row-${row.id}`}>
                <td className="py-2 pr-2 text-mute sm:pr-4"><Label id={`s-${row.id}`} tip={row.tip}>{row.label}</Label></td>
                {ARCHS.map((a) => (
                  <td key={a} className="num py-2 pr-1 text-right sm:pr-4" data-testid={`seq-cell-${row.id}-${a}`}>
                    {available[a] ? row.cell(a) : <span className="text-faint">—</span>}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        ))}
        <tbody>
          <tr className="border-t border-line" data-testid="seq-row-heldout">
            <td className="py-2 pr-2 text-faint sm:pr-4">
              <Label id="seq-heldout" tip="Measured once on held-out validation text, not on your input: how often the SAE keeps the model's top token.">
                Held-out top-1 agreement
              </Label>
            </td>
            {ARCHS.map((a) => {
              const h = info(a)?.heldout;
              return <td key={a} className="num py-2 pr-1 text-right text-faint sm:pr-4">{h ? pct(h.top1_agreement) : '—'}</td>;
            })}
          </tr>
        </tbody>
      </table>
      <p className="mt-4 text-xs text-faint" data-testid="decoding-note">
        {run.decoding.method === 'greedy'
          ? `Decoding: ${describe(run.decoding)}, identical for every model.`
          : `Decoding: sampled (${describe(run.decoding)}), seed ${run.decoding.seed}, with the same random numbers for every model.`}
        {' '}Paragraphs are illustrative, not evidence of truth or causal preservation; the teacher-forced rows are the comparison.
      </p>
    </section>
  );
}
