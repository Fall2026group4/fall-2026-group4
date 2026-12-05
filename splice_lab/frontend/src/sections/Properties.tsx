// §3 The four properties across the four layers, for the base SAEs (verified, precomputed).
import { EvidenceChip, Num, Section, Segmented, SourceChip, Src } from '../components/ui';
import { ARCH, fmt } from '../lib/format';
import { useApp } from '../lib/state';
import type { LayerCell, V } from '../lib/types';
import { LAYERS } from './SpliceLab';

type Key = keyof LayerCell;
const COLS: { key: Key; prop: string; label: string; better: 'lower' | 'higher'; digits: number }[] = [
  { key: 'ev', prop: 'Reconstruction', label: 'Explained variance', better: 'higher', digits: 3 },
  { key: 'delta_ce', prop: 'Behaviour', label: 'Spliced ΔCE (nats)', better: 'lower', digits: 3 },
  { key: 'got_refit_gap', prop: 'Information', label: 'Truth AUROC gap, re-fitted reader', better: 'lower', digits: 3 },
  { key: 'causal_share', prop: 'Causal', label: 'Share of persona effect carried', better: 'higher', digits: 3 },
];

/** Small multiple: one property across the four layers. The y-axis is per panel; the shape is the message. */
function Trend({ values, better }: { values: (V | undefined)[]; better: 'lower' | 'higher' }) {
  const pts = values.map((v, i) => (v ? { i, v: v.v } : null)).filter(Boolean) as { i: number; v: number }[];
  if (pts.length < 2) return null;
  const lo = Math.min(...pts.map((p) => p.v));
  const hi = Math.max(...pts.map((p) => p.v));
  const W = 220, H = 64, pad = 8;
  const x = (i: number) => pad + (i * (W - 2 * pad)) / 3;
  const y = (v: number) => (hi === lo ? H / 2 : pad + ((hi - v) / (hi - lo)) * (H - 2 * pad));
  return (
    <svg viewBox={`0 0 ${W} ${H + 18}`} className="w-full max-w-[240px]" role="img" aria-label={`trend across layers; ${better} is better`}>
      <polyline fill="none" stroke="#a7a7b2" strokeWidth="1.5" points={pts.map((p) => `${x(p.i)},${y(p.v)}`).join(' ')} />
      {values.map((v, i) => (
        <g key={i}>
          {v ? <circle cx={x(i)} cy={y(v.v)} r="3.5" fill="#ededf0" /> : <text x={x(i)} y={H / 2 + 4} textAnchor="middle" fill="#868692" fontSize="11">–</text>}
          <text x={x(i)} y={H + 14} textAnchor="middle" fill="#868692" fontSize="11" fontFamily="JetBrains Mono">L{LAYERS[i]}</text>
        </g>
      ))}
    </svg>
  );
}

export function Properties() {
  const { research, sel, setSel } = useApp();
  const arch = (sel.arch === 'batchtopk' ? 'topk' : sel.arch) as 'relu' | 'topk' | 'jumprelu';
  if (!research) return null;
  const L = research.layers;
  const cells = LAYERS.map((l) => L[String(l) as '1'].arch[arch]);
  const reg = research.within_layer;
  const beh = reg.find((r) => r.predictor === 'log_owt_nmse' && r.outcome === 'owt_delta_ce');
  const truth = reg.find((r) => r.predictor === 'log_owt_nmse' && r.outcome === 'got_logistic_gap');
  const l11 = L['11'].arch;

  return (
    <Section
      id="properties"
      index="03 · Four properties"
      title="Same SAE, four verdicts"
      lead={
        <p>
          The base SAEs (3,072 latents, about 128 active per token) at the four layers. Each column answers one of the four questions.
          Reading across a row shows that one SAE can look good on one property and poor on another.
        </p>
      }
      aside={
        <div className="flex items-center gap-3">
          <Segmented label="Architecture" value={arch} onChange={(a) => setSel({ ...sel, arch: a })} options={(['relu', 'topk', 'jumprelu'] as const).map((a) => ({ value: a, label: ARCH[a] }))} />
          <SourceChip mode="precomputed" />
        </div>
      }
    >
      <div className="overflow-x-auto">
        <table className="tbl min-w-[860px]">
          <thead>
            <tr>
              <th className="w-24">Layer</th>
              {COLS.map((c) => (
                <th key={c.key}>
                  <span className="block text-fg">{c.prop}</span>
                  {c.label} {c.better === 'lower' ? '↓' : '↑'}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {LAYERS.map((l, i) => {
              const row = L[String(l) as '1'];
              const c = cells[i];
              return (
                <tr key={l} className={l === sel.layer ? 'bg-s1' : ''}>
                  <td>
                    <span className="num text-lg">L{l}</span>
                    <span className="block text-xs text-faint">{row.hook}</span>
                  </td>
                  <td><Cell x={c.ev} /><Sub>L0 <Num x={c.l0} digits={1} sd={false} /></Sub></td>
                  <td>
                    <Cell x={c.delta_ce} />
                    <Sub>KL <Num x={c.kl} sd={false} /> · top-1 <Num x={c.top1} sd={false} /></Sub>
                    <Sub>
                      vs random error: <Num x={c.delta_ce_random} sd={false} /> · ratio <Num x={c.damage_ratio} digits={2} sd={false} />
                    </Sub>
                  </td>
                  <td>
                    {c.got_refit_gap ? (
                      <>
                        <Cell x={c.got_refit_gap} />
                        <Sub>frozen reader <Num x={c.got_frozen_gap} sd={false} /> vs noise <Num x={c.got_frozen_gap_noise} sd={false} /></Sub>
                        {!row.got_informative && <Sub>original truth AUROC {fmt(row.got_original_auroc.v, 2)}: too weak to test, descriptive only</Sub>}
                      </>
                    ) : (
                      <>
                        <span className="text-sm text-faint">Not measurable</span>
                        <Sub>original truth AUROC {fmt(row.got_original_auroc.v, 2)} (chance ≈ 0.5)</Sub>
                      </>
                    )}
                  </td>
                  <td>
                    <Cell x={c.causal_share} />
                    {row.causal_site ? <Sub>{row.causal_site}</Sub> : <Sub>site not studied at this layer</Sub>}
                  </td>
                </tr>
              );
            })}
            <tr>
              <td className="text-xs text-faint">trend</td>
              {COLS.map((c) => (
                <td key={c.key}><Trend values={cells.map((x) => x[c.key] as V | undefined)} better={c.better} /></td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      <div className="mt-8 grid gap-6 lg:grid-cols-3">
        <Reading title="Reconstruction and behaviour degrade together with depth">
          Explained variance falls and spliced ΔCE rises from L1 to L11, and the SAE’s error does more damage than random error of the same
          size{c2(beh)}.
        </Reading>
        <Reading title="…but reconstruction does not predict truth loss">
          Within a layer, SAEs with lower reconstruction error do not lose less truth information
          {truth ? <> (the formal test passes at Holm p = <span className="num">{fmt(truth.p_holm, 3)}</span> but vanishes without architecture effects)</> : null}.
          Frozen readers lose almost as much under random noise as under the SAE, so they overstate the loss.
        </Reading>
        <Reading title="…and higher explained variance does not mean more causal effect">
          At L11 TopK explains more variance than ReLU (<Num x={l11.topk.ev} sd={false} /> vs <Num x={l11.relu.ev} sd={false} />) but
          carries a smaller share of the persona effect (<Num x={l11.topk.causal_share} sd={false} /> vs{' '}
          <Num x={l11.relu.causal_share} sd={false} />). Sparsity was matched on web text only, so this shows the properties can disagree,
          not which architecture is better.
        </Reading>
      </div>
      <p className="mt-6 flex flex-wrap items-center gap-2 text-xs text-faint">
        Labels: reconstruction <EvidenceChip ev="test" /> others <EvidenceChip ev="validation" /> · mean ± sd over 3 seeds · hover a number for its
        source. Sources: <Src path={cells[0].ev?.src ?? ''} />, <Src path={cells[0].delta_ce?.src ?? ''} />, <Src path={cells[2].got_refit_gap?.src ?? ''} />,{' '}
        <Src path={cells[0].causal_share?.src ?? ''} />
      </p>
    </Section>
  );
}

function c2(beh?: { beta: number; p_holm: number }) {
  if (!beh) return null;
  return <>; within a layer, higher reconstruction error predicts more behavioural damage (β = <span className="num">{fmt(beh.beta, 3)}</span>, Holm p = <span className="num">{fmt(beh.p_holm, 4)}</span>)</>;
}

function Cell({ x }: { x?: V }) {
  return (
    <div className="flex items-center gap-2 text-lg">
      <Num x={x} />
    </div>
  );
}

function Sub({ children }: { children: React.ReactNode }) {
  return <span className="mt-1 block text-xs text-mute">{children}</span>;
}

function Reading({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div>
      <h3 className="font-semibold">{title}</h3>
      <p className="mt-2 text-sm text-mute">{children}</p>
    </div>
  );
}
