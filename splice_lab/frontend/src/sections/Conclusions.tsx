// §6 Conclusions and limitations. Numbers are read from research.json; claims without a number cite their source file.
import type { ReactNode } from 'react';
import { EvidenceChip, Num, Section, Src } from '../components/ui';
import { fmt } from '../lib/format';
import { useApp } from '../lib/state';
import type { Evidence } from '../lib/types';

function Claim({ n, ev, title, children, src }: { n: string; ev: Evidence; title: string; children: ReactNode; src: string }) {
  return (
    <li className="grid gap-2 border-t border-line py-5 sm:grid-cols-[3rem_1fr]">
      <span className="num text-faint">{n}</span>
      <div>
        <div className="flex flex-wrap items-center gap-3">
          <h3 className="text-lg font-semibold">{title}</h3>
          <EvidenceChip ev={ev} />
        </div>
        <p className="mt-2 max-w-prose text-mute">{children}</p>
        <p className="mt-2"><Src path={src} /></p>
      </div>
    </li>
  );
}

export function Conclusions() {
  const { research } = useApp();
  if (!research) return null;
  const L = research.layers;
  const ratios = Object.values(L).flatMap((r) => Object.values(r.arch).map((c) => c.damage_ratio?.v ?? NaN));
  const below1 = Object.values(L).flatMap((r) => Object.values(r.arch)).filter((c) => (c.damage_ratio?.min as number) < 1).length;
  const scaled = research.methods.find((m) => m.id === 'scaled')!;
  const kl = research.methods.find((m) => m.id === 'kl_finetune')!;
  const dce = scaled.rows.filter((r) => r.metric === 'Spliced ΔCE' && r.pct !== undefined).map((r) => r.pct!);
  const klDce = kl.rows.filter((r) => r.metric === 'Spliced ΔCE').map((r) => r.pct!);
  const klCausal = kl.rows.find((r) => r.property === 'causal' && r.outcome === 'regressed');
  const refit = (['8', '11'] as const).flatMap((l) => Object.values(L[l].arch).map((c) => c.got_refit_gap?.v ?? NaN));
  const truthRows = scaled.rows.filter((r) => r.metric === 'GoT re-fitted truth gap');

  return (
    <Section id="conclusions" index="06 · Conclusions" title="Necessary, not sufficient" lead={<p>What the evidence supports, how strongly, and where it stops.</p>}>
      <ol>
        <Claim n="C1" ev="validation" title="SAE errors are not random: they hit what the model uses" src={L['8'].arch.topk.damage_ratio?.src ?? ''}>
          At matched error size, the SAE reconstruction raises next-token loss more than random error at every layer studied here (mean
          ratio <span className="num text-fg">{fmt(Math.min(...ratios), 2)}</span>–<span className="num text-fg">{fmt(Math.max(...ratios), 2)}</span> across
          layers and architectures). Individual runs fall below 1 in {below1} early-layer cells.
        </Claim>
        <Claim n="C2" ev="validation" title="Reconstruction tracks behaviour, not truth information or causal effect" src={L['8'].arch.topk.got_refit_gap?.src ?? ''}>
          Better reconstruction predicts less behavioural damage within a layer, but not less truth loss, and a higher explained variance
          can come with a smaller causal share (L11: TopK <Num x={L['11'].arch.topk.ev} sd={false} /> EV, <Num x={L['11'].arch.topk.causal_share} sd={false} /> causal;
          ReLU <Num x={L['11'].arch.relu.ev} sd={false} /> EV, <Num x={L['11'].arch.relu.causal_share} sd={false} /> causal).
        </Claim>
        <Claim n="C3" ev="validation" title="Re-fitted readers still find a real truth loss" src={L['8'].arch.topk.got_refit_gap?.src ?? ''}>
          Frozen probes overstate the loss (random noise of the same size costs them almost as much), but probes re-fitted on the
          reconstruction still lose <span className="num text-fg">{fmt(Math.min(...refit), 3)}</span>–<span className="num text-fg">{fmt(Math.max(...refit), 3)}</span>{' '}
          AUROC at L8 and L11, where the original truth reader is informative.
        </Claim>
        <Claim n="C4" ev="confirmed test" title="Scaling data and width helps reconstruction and behaviour, on held-out data" src={scaled.rows[0].src}>
          Spliced ΔCE improved by <span className="num text-fg">{fmt(Math.min(...dce), 0)}</span>–<span className="num text-fg">{fmt(Math.max(...dce), 0)}</span> % for TopK
          at L1/L8/L11. The truth gap did not change detectably (
          {truthRows.map((r, i) => (
            <span key={r.layer}>{i ? '; ' : ''}L{r.layer} <span className="num">{fmt(r.before, 3)} → {fmt(r.after, 3)}</span></span>
          ))}
          ): an absence of evidence, not evidence of absence.
        </Claim>
        <Claim n="C5" ev="confirmed test" title="Optimising behaviour directly is a trade-off" src={kl.rows[0].src}>
          The KL fine-tune lowered spliced ΔCE by a further <span className="num text-fg">{fmt(Math.min(...klDce), 0)}</span>–<span className="num text-fg">{fmt(Math.max(...klDce), 0)}</span> %,
          reconstruction got slightly worse, and {klCausal ? <>the causal share fell at L{klCausal.layer} (<span className="num">{fmt(klCausal.before, 3)} → {fmt(klCausal.after, 3)}</span>, validation)</> : 'the causal share did not improve'}.
        </Claim>
        <Claim n="N1" ev="validation" title="Training on truth statements fooled one reader, not the others" src="results/geometry_of_truth/multilayer_finetune/criteria.json">
          Method A lowered the frozen-MLP truth gap in a minority of cells; the other readers, behaviour and the causal share did not move.
        </Claim>
      </ol>
      <div className="mt-10 grid gap-8 lg:grid-cols-2">
        <div>
          <h3 className="text-lg font-semibold">Negative and inconclusive results</h3>
          <ul className="mt-3 grid list-disc gap-2 pl-5 text-sm text-mute">
            <li>The truth-subspace penalty improved truth retention in distribution but did not replicate on fresh, held-out cities. <Src path="results/cross_model/xf_fresh_cities_test/README.md" /></li>
            <li>Whether the model’s behaviour is mediated by SAE features is inconclusive: a random-decoder control also passes the mediation rule. <Src path="results/repe/sae_in_the_loop_mediation/" /></li>
            <li>Architecture rankings on task metrics are not robust: they change when task-level sparsity is matched. <Src path="results/shared/e1_task_l0_matched_topk/" /></li>
            <li>The held-out causal improvement at L8 is fragile, and a pre-registered negative control failed at L8 and L11. <Src path="results/repe/repe_lm_test_evaluation/" /></li>
          </ul>
        </div>
        <div>
          <h3 className="text-lg font-semibold">Limitations</h3>
          <ul className="mt-3 grid list-disc gap-2 pl-5 text-sm text-mute">
            <li>Most results are validation findings; only the items labelled “confirmed test” passed a single pre-registered held-out run.</li>
            <li>Sparsity is matched on web text only; on task prompts the architectures fire different numbers of latents.</li>
            <li>The GPT-2 SAEs work only up to 128 tokens, so the live demo is limited to short prompts.</li>
            <li>A single prompt in the Splice Lab is one noisy sample; the reference bands and verified tables are the evidence.</li>
            <li>Gemma uses a different, public SAE family and is not ranked against GPT-2.</li>
            <li>Three seeds per cell: differences smaller than the minimum detectable effect are reported as “no clear change”.</li>
          </ul>
        </div>
      </div>
    </Section>
  );
}
