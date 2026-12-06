import { Num, Section } from '../components/ui';
import { fmt, research } from '../lib/format';
import type { MethodRow, Outcome } from '../lib/types';

const LAYERS = ['1', '3', '8', '11'] as const;
const OUTCOME: Record<Outcome, { label: string; cls: string }> = {
  improved: { label: 'improved', cls: 'text-good' },
  no_clear_change: { label: 'no clear change', cls: 'text-mute' },
  regressed: { label: 'worse', cls: 'text-bad' },
  not_creditable: { label: 'not creditable', cls: 'text-warn' },
};

function LayerTable() {
  const L = research.layers;
  return (
    <div className="overflow-x-auto">
      <table className="tbl min-w-[720px]">
        <thead>
          <tr>
            <th>GPT-2 layer</th>
            <th>Reconstruction<span className="block normal-case tracking-normal">explained variance ↑</span></th>
            <th>Predictions<span className="block normal-case tracking-normal">loss increase, nats ↓</span></th>
            <th>Truth information<span className="block normal-case tracking-normal">probe AUROC lost ↓</span></th>
            <th>Causal effect<span className="block normal-case tracking-normal">share carried ↑</span></th>
          </tr>
        </thead>
        <tbody>
          {LAYERS.map((l) => {
            const row = L[l];
            const c = row.arch.topk;
            return (
              <tr key={l}>
                <td className="num">{l}</td>
                <td><Num x={c.ev} /></td>
                <td><Num x={c.delta_ce} /></td>
                <td>
                  {!c.got_refit_gap ? (
                    <span className="text-faint">not measurable</span>
                  ) : (
                    <>
                      <Num x={c.got_refit_gap} />
                      {!row.got_informative && <span className="text-faint"> (weak probe)</span>}
                    </>
                  )}
                </td>
                <td><Num x={c.causal_share} /></td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function MethodTable() {
  const pick = (id: string, keep: (r: MethodRow) => boolean) => {
    const m = research.methods.find((x) => x.id === id)!;
    return { name: m.name, what: m.what, rows: m.rows.filter((r) => r.architecture === 'topk' && keep(r)) };
  };
  const groups = [
    pick('scaled', (r) => [8, 11].includes(r.layer) && ['Spliced ΔCE', 'GoT re-fitted truth gap'].includes(r.metric)),
    pick('kl_finetune', (r) => ['Spliced ΔCE', 'OWT NMSE', 'Causal share T_rec/T_full'].includes(r.metric)),
  ];
  const label: Record<string, string> = {
    'Spliced ΔCE': 'Loss increase (predictions)',
    'GoT re-fitted truth gap': 'Truth AUROC lost',
    'OWT NMSE': 'Reconstruction error',
    'Causal share T_rec/T_full': 'Causal share carried',
  };
  return (
    <div className="grid gap-8 lg:grid-cols-2">
      {groups.map((g) => (
        <div key={g.name} className="min-w-0">
          <h4 className="font-semibold">{g.name}</h4>
          <p className="mt-1 text-sm text-mute">{g.what}</p>
          <div className="mt-3 overflow-x-auto">
          <table className="tbl min-w-[460px]">
            <thead>
              <tr><th>Layer</th><th>Measure</th><th>Before → after</th><th>Result</th></tr>
            </thead>
            <tbody>
              {g.rows.map((r) => (
                <tr key={`${r.metric}-${r.layer}`} title={`${r.ev} · ${r.src}`}>
                  <td className="num">{r.layer}</td>
                  <td>{label[r.metric] ?? r.metric}</td>
                  <td className="num whitespace-nowrap">{fmt(r.before)} → {fmt(r.after)}</td>
                  <td className={OUTCOME[r.outcome].cls}>
                    {OUTCOME[r.outcome].label}
                    {r.ev !== 'confirmed test' && <span className="text-faint"> ({r.ev})</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          </div>
        </div>
      ))}
    </div>
  );
}

export function Results() {
  const L = research.layers;
  const g = research.gemma.manuscript.ladder;
  return (
    <Section id="results" title="Results">
      <h3 className="text-lg font-semibold">The four properties across layers</h3>
      <p className="mt-2 max-w-prose text-mute">
        Our TopK SAEs (3,072 features, 128 active per token) at four GPT-2 layers. Mean ± sd over three seeds. Reconstruction is measured on
        held-out test data, the other columns on validation data.
      </p>
      <div className="mt-5"><LayerTable /></div>

      <ul className="mt-8 grid max-w-prose list-disc gap-3 pl-5 text-mute">
        <li>
          <span className="text-fg">Reconstruction and predictions degrade together with depth.</span> Explained variance falls from{' '}
          <Num x={L['1'].arch.topk.ev} sd={false} /> to <Num x={L['11'].arch.topk.ev} sd={false} /> and the loss increase grows from{' '}
          <Num x={L['1'].arch.topk.delta_ce} sd={false} /> to <Num x={L['11'].arch.topk.delta_ce} sd={false} /> nats.
        </li>
        <li>
          <span className="text-fg">The SAE’s error is not like random noise.</span> At the same error size, the SAE reconstruction damages
          predictions more than random noise in almost every case; with Gemma-2-2B this holds for {g.n_sae_worse_than_random} of {g.n_saes}{' '}
          public SAEs.
        </li>
        <li>
          <span className="text-fg">Reconstruction does not predict truth or causal preservation.</span> At layer 11 TopK reconstructs better
          than ReLU (<Num x={L['11'].arch.topk.ev} sd={false} /> vs <Num x={L['11'].arch.relu.ev} sd={false} />) but carries less of the causal
          effect (<Num x={L['11'].arch.topk.causal_share} sd={false} /> vs <Num x={L['11'].arch.relu.causal_share} sd={false} />).
        </li>
      </ul>

      <h3 className="mt-12 text-lg font-semibold">Training better SAEs</h3>
      <p className="mt-2 max-w-prose text-mute">
        Each method improved what it was trained for and little else. Results are confirmed on held-out test data unless marked otherwise.
      </p>
      <div className="mt-5"><MethodTable /></div>
      <p className="mt-6 max-w-prose text-sm text-mute">
        Fine-tuning on true/false statements (layers 3 and 8) lowered the truth loss seen by one fixed probe in a minority of cases, while
        re-fitted probes, predictions and causal effects did not change (validation).
      </p>
    </Section>
  );
}
