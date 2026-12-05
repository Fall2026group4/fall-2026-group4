// §5 Cross-model evidence on Gemma-2-2B: manuscript results, then post-manuscript results in a separate, labelled block.
import { Callout, EvidenceChip, Num, Section, SourceChip, Src } from '../components/ui';
import { fmt } from '../lib/format';
import { useApp } from '../lib/state';

export function Gemma() {
  const { research } = useApp();
  if (!research) return null;
  const g = research.gemma;
  const lad = g.manuscript.ladder;
  return (
    <Section
      id="gemma"
      index="05 · Cross-model"
      title="Does it hold on a bigger model?"
      lead={
        <p>
          The same splicing test on {g.model}. These are public SAEs from a different family, trained differently, so the numbers are not
          comparable with GPT-2 layer by layer and the layers are not ranked. Gemma is precomputed, not live.
        </p>
      }
      aside={<SourceChip mode="precomputed" />}
    >
      <div className="grid gap-8 lg:grid-cols-[1.4fr_1fr]">
        <div className="overflow-x-auto">
          <p className="eyebrow mb-2">In the manuscript</p>
          <table className="tbl min-w-[620px]">
            <thead>
              <tr>
                <th>Layer</th>
                <th className="text-right">L0</th>
                <th className="text-right">EV ↑</th>
                <th className="text-right">ΔCE SAE ↓</th>
                <th className="text-right">ΔCE random</th>
                <th className="text-right">KL ↓</th>
                <th className="text-right">Top-1 ↑</th>
                <th className="text-right">SAE − random, 95 % CI</th>
              </tr>
            </thead>
            <tbody>
              {g.manuscript.per_layer.map((r) => {
                const ci = r.paired_d.ci95 as number[];
                return (
                  <tr key={r.layer}>
                    <td className="num">L{r.layer}</td>
                    <td className="text-right"><Num x={r.l0} digits={1} sd={false} /></td>
                    <td className="text-right"><Num x={r.ev} sd={false} /></td>
                    <td className="text-right text-sae"><Num x={r.delta_ce_sae} sd={false} /></td>
                    <td className="text-right text-rand"><Num x={r.delta_ce_random} sd={false} /></td>
                    <td className="text-right"><Num x={r.kl} sd={false} /></td>
                    <td className="text-right"><Num x={r.top1} sd={false} /></td>
                    <td className="num whitespace-nowrap text-right">
                      {fmt(r.paired_d.v, 3)} <span className="text-faint">[{fmt(ci[0], 3)}, {fmt(ci[1], 3)}]</span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="mt-4">
            As in GPT-2, the SAE’s error hurts the next-token loss more than random error of the same size at every layer tested, and in{' '}
            <span className="num text-fg">{lad.n_sae_worse_than_random}</span> of <span className="num text-fg">{lad.n_saes}</span> Gemma Scope SAEs of
            different widths and sparsities (SAE/random ratio <span className="num">{fmt(lad.ratio_min, 2)}</span>–<span className="num">{fmt(lad.ratio_max, 2)}</span>).
          </p>
          <p className="mt-3 flex flex-wrap items-center gap-2 text-xs text-faint">
            <EvidenceChip ev="validation" /> 512 Pile documents · <Src path={g.manuscript.per_layer[0].ev.src} /> · <Src path={lad.src} />
          </p>
        </div>

        <div className="rounded-lg border border-dashed border-warn p-5">
          <p className="font-mono text-xs uppercase tracking-[0.14em] text-warn">Post-manuscript</p>
          <p className="mt-2 text-sm text-mute">{g.post_manuscript.label}. Not part of the manuscript’s conclusions.</p>
          <h3 className="mt-5 font-semibold">Causal share on Gemma (M4-G)</h3>
          <ul className="mt-2 grid gap-1.5">
            {g.post_manuscript.m4g_causal.map((c) => (
              <li key={c.layer} className="flex justify-between gap-4 text-sm">
                <span className="text-mute">L{c.layer} · {c.site}</span>
                <Num x={c.causal_share} sd={false} />
              </li>
            ))}
          </ul>
          <p className="mt-2 text-sm text-mute">The same pattern as GPT-2: near-complete at an early slot token, lower at later final-token sites.</p>
          <h3 className="mt-5 font-semibold">Registered status of later results</h3>
          <ul className="mt-2 grid gap-3">
            {g.post_manuscript.registry_rows.map((r) => (
              <li key={r.result} className="text-sm">
                <p className="text-fg">{r.result}</p>
                <p className="mt-0.5 text-xs text-mute">{r.status}</p>
              </li>
            ))}
          </ul>
          <p className="mt-4 text-xs text-faint">
            <Src path={g.post_manuscript.registry_rows[0]?.registry ?? ''} />
          </p>
        </div>
      </div>
      <div className="mt-6">
        <Callout>Gemma Scope SAEs were trained on 1,024-token contexts and are evaluated in distribution; the GPT-2 SAEs only work up to 128 tokens.</Callout>
      </div>
    </Section>
  );
}
