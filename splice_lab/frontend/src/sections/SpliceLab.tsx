// §2 Splice Lab: live GPT-2 next-token prediction with the SAE reconstruction spliced in, plus both controls.
import { useEffect, useMemo, useState } from 'react';
import { ArmKey, Callout, Section, Segmented, Select, SourceChip, Src } from '../components/ui';
import { ARCH, fmt, pct, shortHash, tok } from '../lib/format';
import { DEFAULT_PROMPT, useApp } from '../lib/state';
import type { Arch, Catalog, Pct, SpliceResult } from '../lib/types';
import { N_RANDOM, useSplice } from '../lib/useSplice';
import { useVerifiedRefs } from '../lib/verifiedRefs';

export const LAYERS = [1, 3, 8, 11] as const;
export const sid = (layer: number, method: string, arch: string, seed: number) => `L${layer}/${method}/${arch}/s${seed}`;

/** Options for the four selectors, derived only from the served catalog. */
export function useOptions(catalog: Catalog | null, layer: number, method: string, arch: Arch) {
  return useMemo(() => {
    const es = catalog?.entries ?? [];
    const atL = es.filter((e) => e.layer === layer);
    const methods = [...new Set(atL.map((e) => e.method))];
    const archs = [...new Set(atL.filter((e) => e.method === method).map((e) => e.architecture))] as Arch[];
    const seeds = [...new Set(atL.filter((e) => e.method === method && e.architecture === arch).map((e) => e.seed))].sort((a, b) => a - b);
    return { methods, archs, seeds };
  }, [catalog, layer, method, arch]);
}

function NextToken({ r }: { r: SpliceResult }) {
  const max = Math.max(...r.final.top.map((t) => Math.max(t.p_original, t.p_sae, t.p_random_max)), 1e-9);
  const w = (p: number) => `${(100 * p) / max}%`;
  const a = r.final.argmax_token;
  const same = r.final.top1_same_sae;
  return (
    <div>
      <p className="text-lg">
        After <span className="num rounded-sm bg-s2 px-1.5">…{tok(r.tokens.slice(-3).join(''))}</span>, GPT-2 predicts{' '}
        <span className="num text-fg">“{tok(a.original)}”</span>.{' '}
        {same ? (
          <>With the SAE spliced in it still predicts <span className="num text-sae">“{tok(a.sae)}”</span>.</>
        ) : (
          <>With the SAE spliced in it predicts <span className="num text-sae">“{tok(a.sae)}”</span> instead.</>
        )}{' '}
        <span className="text-mute">
          Random error of the same size keeps the top token in {Math.round(r.final.top1_same_random_rate * N_RANDOM)} of {r.controls.n_random} draws.
        </span>
      </p>
      <div className="mt-5 grid gap-3" role="table" aria-label="Next-token probabilities">
        <div role="row" className="grid grid-cols-[7.5rem_1fr_4.5rem] gap-3 text-xs text-faint">
          <span role="columnheader" className="eyebrow">token</span>
          <span role="columnheader" className="eyebrow">probability</span>
          <span role="columnheader" className="eyebrow text-right">SAE rank</span>
        </div>
        {r.final.top.map((t) => (
          <div role="row" key={t.token_id} className="grid grid-cols-[7.5rem_1fr_4.5rem] items-center gap-3">
            <span role="cell" className="num truncate text-sm" title={JSON.stringify(t.token)}>{tok(t.token)}</span>
            <div role="cell" className="grid gap-[3px]">
              <Bar w={w(t.p_original)} cls="bg-orig" label={`original ${pct(t.p_original)}`} />
              <Bar w={w(t.p_sae)} cls="bg-sae" label={`SAE ${pct(t.p_sae)}`} />
              <div className="relative h-2">
                <div className="absolute h-2 rounded-sm bg-rand/80" style={{ width: w(t.p_random_mean) }} />
                <div className="absolute top-[3px] h-[2px] bg-rand" style={{ left: w(t.p_random_min), width: `calc(${w(t.p_random_max)} - ${w(t.p_random_min)})` }} />
                <span className="sr-only">random mean {pct(t.p_random_mean)}</span>
              </div>
            </div>
            <span role="cell" className="num text-right text-sm text-mute">
              {t.rank_sae === t.rank_original ? t.rank_sae : <span className="text-fg">{t.rank_original}→{t.rank_sae}</span>}
            </span>
          </div>
        ))}
      </div>
      <div className="mt-4 flex flex-wrap gap-x-5 gap-y-1">
        <ArmKey arm="orig" />
        <ArmKey arm="sae" />
        <ArmKey arm="rand" />
        <span className="text-sm text-faint">thin line: range over {r.controls.n_random} random draws</span>
      </div>
    </div>
  );
}

function Bar({ w, cls, label }: { w: string; cls: string; label: string }) {
  return (
    <div className="flex h-2 items-center" title={label}>
      <div className={`h-2 rounded-sm ${cls}`} style={{ width: w, minWidth: '1px' }} />
      <span className="sr-only">{label}</span>
    </div>
  );
}

/** Where this prompt falls among 512 held-out documents for the same SAE (research reference distribution). */
function RefStrip({ label, sae, rand, value, valueRand, lo, hi }: { label: string; sae: Pct; rand: Pct; value: number; valueRand: number; lo: number; hi: number }) {
  const x = (v: number) => `${Math.min(100, Math.max(0, ((v - lo) / (hi - lo)) * 100))}%`;
  const band = (p: Pct, cls: string, top: string) => (
    <>
      <div className={`absolute h-1.5 rounded-full ${cls} opacity-35`} style={{ left: x(p.p10), width: `calc(${x(p.p90)} - ${x(p.p10)})`, top }} />
      <div className={`absolute h-1.5 rounded-full ${cls}`} style={{ left: x(p.p25), width: `calc(${x(p.p75)} - ${x(p.p25)})`, top }} />
    </>
  );
  return (
    <div>
      <div className="flex justify-between text-sm">
        <span className="text-mute">{label}</span>
        <span className="num text-faint">{fmt(lo, 2)} – {fmt(hi, 2)}</span>
      </div>
      <div className="relative mt-2 h-9 rounded-sm bg-s2">
        {band(sae, 'bg-sae', '9px')}
        {band(rand, 'bg-rand', '22px')}
        <div className="absolute top-0 h-9 w-[2px] bg-sae" style={{ left: x(value) }} title={`this prompt, SAE: ${fmt(value)}`} />
        <div className="absolute top-0 h-9 w-[2px] bg-rand" style={{ left: x(valueRand) }} title={`this prompt, random: ${fmt(valueRand)}`} />
      </div>
    </div>
  );
}

function TokenHeat({ r }: { r: SpliceResult }) {
  const max = Math.max(...r.per_position.map((p) => p.kl_sae), 1e-6);
  return (
    <div>
      <p className="eyebrow mb-2">Damage per position · KL(original ‖ SAE) for the prediction after each token</p>
      <p className="flex flex-wrap gap-[3px] leading-7">
        {r.per_position.map((p) => {
          const a = Math.sqrt(p.kl_sae / max);
          return (
            <span
              key={p.position}
              className="num rounded-sm px-1 text-sm"
              style={{ background: `rgba(200,245,96,${(0.06 + 0.7 * a).toFixed(3)})`, color: a > 0.55 ? '#0b0b0d' : '#ededf0' }}
              title={`position ${p.position} · KL ${fmt(p.kl_sae, 4)} (random mean ${fmt(p.kl_random_mean, 4)})${p.top1_same_sae ? '' : ' · top-1 changed'}${p.spliced ? '' : ' · not spliced'}`}
            >
              {tok(p.token)}
              {!p.top1_same_sae && <span className="text-bad">•</span>}
            </span>
          );
        })}
      </p>
      <p className="mt-2 text-xs text-faint">Brighter = larger change. <span className="text-bad">•</span> = the top prediction changed at that position.</p>
    </div>
  );
}

function Metrics({ r }: { r: SpliceResult }) {
  const { sae, identity, random } = r.prompt;
  const row = (name: string, cls: string, kl: string, dce: string, t1: string) => (
    <tr>
      <td className={cls}>{name}</td>
      <td className="num text-right">{kl}</td>
      <td className="num text-right">{dce}</td>
      <td className="num text-right">{t1}</td>
    </tr>
  );
  const rng = (s: { mean: number; min: number; max: number }, d = 3) => `${fmt(s.mean, d)} [${fmt(s.min, d)}, ${fmt(s.max, d)}]`;
  return (
    <table className="tbl">
      <thead>
        <tr>
          <th>Whole prompt ({sae.n_predictions} predictions)</th>
          <th className="text-right">KL ↓</th>
          <th className="text-right">ΔCE (nats) ↓</th>
          <th className="text-right">Top-1 agreement ↑</th>
        </tr>
      </thead>
      <tbody>
        {row('SAE reconstruction', 'text-sae', fmt(sae.kl_mean, 4), fmt(sae.delta_ce, 4), pct(sae.top1_agreement))}
        {row(`Random error, ${r.controls.n_random} draws (mean [min, max])`, 'text-rand', rng(random.kl_mean, 4), rng(random.delta_ce, 4), `${pct(random.top1_agreement.mean)}`)}
        {row('Identity (must be zero)', 'text-ident', fmt(identity.kl_mean, 4), fmt(identity.delta_ce, 4), pct(identity.top1_agreement))}
      </tbody>
    </table>
  );
}

export function SpliceLab() {
  const { catalog, research, mode, fallback, sel, setSel, prompt, setPrompt, health, forceRecorded } = useApp();
  const refs = useVerifiedRefs();
  const [draft, setDraft] = useState(prompt);
  const [positions, setPositions] = useState<'all_non_bos' | 'final'>('all_non_bos');
  const [run, setRun] = useState(0);
  const { methods, archs, seeds } = useOptions(catalog, sel.layer, sel.method, sel.arch);

  // keep the selection valid when the layer changes (methods differ per layer)
  useEffect(() => {
    if (!catalog) return;
    if (!methods.includes(sel.method)) setSel({ ...sel, method: 'base' });
    else if (!archs.includes(sel.arch)) setSel({ ...sel, arch: archs.includes('topk') ? 'topk' : archs[0] });
    else if (!seeds.includes(sel.seed)) setSel({ ...sel, seed: seeds[0] });
  }, [catalog, methods, archs, seeds, sel, setSel]);

  // recorded mode: only recorded prompts (every token replaced) can be shown
  useEffect(() => {
    if (mode === 'recorded') setPositions('all_non_bos');
  }, [mode]);
  useEffect(() => {
    if (mode === 'recorded' && fallback && !fallback.prompts.some((p) => p.text === prompt)) {
      setPrompt(fallback.prompts[0].text);
      setDraft(fallback.prompts[0].text);
    }
  }, [mode, fallback, prompt, setPrompt]);

  // first run as soon as the data mode is known; afterwards rerun on every selector change
  useEffect(() => {
    if (mode !== 'connecting' && catalog) setRun((n) => n + 1);
  }, [mode, catalog, sel, positions, prompt]);

  const saeId = catalog ? sid(sel.layer, sel.method, sel.arch, sel.seed) : null;
  const inCatalog = !!catalog?.entries.some((e) => e.sae_id === saeId);
  const st = useSplice(prompt, inCatalog ? saeId : null, positions, run);
  const recordedIds = new Set(fallback?.sae_ids ?? []);
  const isRecorded = (id: string) => mode !== 'recorded' || recordedIds.has(id);
  const label = (m: string) => catalog?.methods[m]?.label ?? m;
  const ref = research?.reference_distribution.by_sae[`L${sel.layer}/${sel.method}/${sel.arch}`];
  const verifiedRef = saeId ? refs[saeId] : undefined;
  const r = st.status === 'done' ? st.data : null;

  return (
    <Section
      id="lab"
      index="02 · Splice Lab"
      title="Splice an SAE into GPT-2 and watch the next token"
      lead={
        <p>
          Type a prompt, pick a layer and an SAE. GPT-2 Small runs three times on the same tokens: unchanged, with the activation at
          that layer replaced by the SAE’s reconstruction, and with the activation replaced by a random error of exactly the same size
          (the fair baseline). If the SAE were a faithful stand-in, its bars would match the original.
        </p>
      }
      aside={<SourceChip mode={mode} />}
    >
      <div className="card grid gap-5 p-5">
        <div className="grid gap-2">
          <label htmlFor="prompt" className="eyebrow">
            Prompt{' '}
            {mode === 'recorded' &&
              (!forceRecorded && health?.status === 'starting'
                ? '· recorded prompts only (backend is loading GPT-2; switches to live automatically)'
                : '· recorded prompts only (backend not live)')}
          </label>
          {mode === 'recorded' && fallback ? (
            <select id="prompt" className="field" value={prompt} onChange={(e) => { setPrompt(e.target.value); setDraft(e.target.value); }}>
              {fallback.prompts.map((p) => (
                <option key={p.id} value={p.text}>{p.rule}: {p.text.slice(0, 90)}{p.text.length > 90 ? '…' : ''}</option>
              ))}
            </select>
          ) : (
            <form
              className="flex flex-col gap-2 sm:flex-row"
              onSubmit={(e) => {
                e.preventDefault();
                if (draft === prompt) setRun((n) => n + 1);
                else setPrompt(draft);
              }}
            >
              <textarea id="prompt" rows={2} maxLength={1200} className="field flex-1 resize-y font-mono text-sm" value={draft} onChange={(e) => setDraft(e.target.value)} />
              <div className="flex gap-2 sm:flex-col">
                <button type="submit" className="btn border-sae text-sae" disabled={mode !== 'live' || !draft.trim()}>Run splice</button>
                <button type="button" className="btn" onClick={() => { setDraft(DEFAULT_PROMPT); setPrompt(DEFAULT_PROMPT); }}>Reset</button>
              </div>
            </form>
          )}
          <p className="text-xs text-faint">At most 127 tokens: the GPT-2 SAEs were trained on 128-token windows and break down beyond them.</p>
        </div>
        <div className="flex flex-wrap items-end gap-5">
          <div className="grid gap-1">
            <span className="eyebrow">Layer</span>
            <Segmented label="Layer" value={sel.layer} onChange={(layer) => setSel({ ...sel, layer })} options={LAYERS.map((l) => ({ value: l, label: `L${l}` }))} />
          </div>
          <Select
            label="Training method"
            value={sel.method}
            onChange={(method) => setSel({ ...sel, method })}
            options={methods.map((m) => ({ value: m, label: label(m), disabled: mode === 'recorded' && ![...recordedIds].some((id) => id.startsWith(`L${sel.layer}/${m}/`)) }))}
          />
          <div className="grid gap-1">
            <span className="eyebrow">Architecture</span>
            <Segmented
              label="Architecture"
              value={sel.arch}
              onChange={(arch) => setSel({ ...sel, arch })}
              options={archs.map((a) => ({ value: a, label: ARCH[a], disabled: !isRecorded(sid(sel.layer, sel.method, a, sel.seed)), hint: isRecorded(sid(sel.layer, sel.method, a, sel.seed)) ? undefined : 'not recorded' }))}
            />
          </div>
          <div className="grid gap-1">
            <span className="eyebrow">Seed</span>
            <Segmented label="Seed" value={sel.seed} onChange={(seed) => setSel({ ...sel, seed })} options={seeds.map((s) => ({ value: s, label: String(s), disabled: !isRecorded(sid(sel.layer, sel.method, sel.arch, s)) }))} />
          </div>
          <div className="grid gap-1">
            <span className="eyebrow">Replace</span>
            <Segmented
              label="Positions replaced"
              value={positions}
              onChange={setPositions}
              options={[
                { value: 'all_non_bos', label: 'every token' },
                { value: 'final', label: 'last token only', disabled: mode === 'recorded', hint: mode === 'recorded' ? 'not recorded' : undefined },
              ]}
            />
          </div>
        </div>
        {catalog?.methods[sel.method] && <p className="text-sm text-mute">{catalog.methods[sel.method].detail}</p>}
      </div>

      <div className="mt-6" aria-live="polite">
        {st.status === 'loading' && !r && <p className="text-mute">Running GPT-2 four ways…</p>}
        {st.status === 'error' && (
          <Callout tone={st.kind === 'input' ? 'warn' : 'bad'}>
            <p className="text-fg">
              {st.kind === 'input' ? 'This prompt cannot be spliced.' : st.kind === 'unverified' ? 'The backend refused: it is not verified for this code.' : st.kind === 'not_recorded' ? 'Not recorded.' : st.kind === 'network' ? 'Backend disconnected.' : 'Backend error.'}
            </p>
            <p>{st.message}</p>
          </Callout>
        )}
      </div>

      {st.status === 'done' && r && (
        <div className={`mt-6 grid gap-6 transition-opacity ${st.status !== 'done' ? 'opacity-50' : ''}`}>
          <div className="grid gap-6 lg:grid-cols-[1.25fr_1fr]">
            <div className="card p-5">
              <div className="mb-4 flex items-center justify-between">
                <p className="eyebrow">Next token · {r.sae_id}</p>
                <SourceChip mode={st.source} />
              </div>
              <NextToken r={r} />
            </div>
            <div className="card grid content-start gap-5 p-5">
              <div>
                <p className="eyebrow mb-2">Verdict for this prompt</p>
                <Verdict r={r} />
              </div>
              {ref ? (
                <div className="grid gap-4">
                  <p className="text-sm text-mute">
                    Is this prompt typical? Bands show the middle 50 % (solid) and 80 % (faint) of {ref.n_docs} held-out web documents ×{' '}
                    {ref.n_seeds} seeds for this SAE family; lines mark this prompt.
                  </p>
                  <RefStrip label="KL, SAE vs random" sae={ref.sae.kl} rand={ref.random.kl} value={r.prompt.sae.kl_mean} valueRand={r.prompt.random.kl_mean.mean} lo={0} hi={Math.max(ref.sae.kl.p90 * 1.6, r.prompt.sae.kl_mean * 1.1, r.prompt.random.kl_mean.mean * 1.1)} />
                  <RefStrip label="Top-1 agreement" sae={ref.sae.top1} rand={ref.random.top1} value={r.prompt.sae.top1_agreement} valueRand={r.prompt.random.top1_agreement.mean} lo={Math.min(ref.sae.top1.p10 * 0.85, r.prompt.sae.top1_agreement)} hi={1} />
                  <p className="text-xs text-faint">
                    {research?.reference_distribution.label}. <Src path={research?.reference_distribution.src ?? ''} />
                  </p>
                </div>
              ) : (
                <p className="text-sm text-faint">No per-document reference distribution was measured for this SAE family (only base and scaled SAEs).</p>
              )}
              {verifiedRef && (
                <p className="text-sm text-mute">
                  Research value for this exact checkpoint on the OWT validation set{verifiedRef.n_docs ? ` (${verifiedRef.n_docs} documents)` : ''}: KL{' '}
                  <span className="num text-fg">{fmt(verifiedRef.kl, 4)}</span>, ΔCE <span className="num text-fg">{fmt(verifiedRef.dce, 4)}</span>
                  {verifiedRef.top1 !== undefined && <>, top-1 <span className="num text-fg">{pct(verifiedRef.top1)}</span></>}. The backend reproduced it within{' '}
                  <span className="num">{verifiedRef.tol}</span> nats.
                </p>
              )}
            </div>
          </div>
          <div className="card grid gap-6 p-5">
            <Metrics r={r} />
            <TokenHeat r={r} />
          </div>
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="card p-5">
              <p className="eyebrow mb-3">Reconstruction at this layer, this prompt ({r.site.positions_reconstructed} positions)</p>
              <dl className="grid grid-cols-2 gap-x-6 gap-y-2 text-sm sm:grid-cols-4">
                {[
                  ['Explained var. ↑', fmt(r.site.explained_variance)],
                  ['Cosine ↑', fmt(r.site.cosine)],
                  ['Active latents (L0)', fmt(r.site.l0, 1)],
                  ['Latents (width)', r.site.d_sae.toLocaleString()],
                ].map(([k, v]) => (
                  <div key={k}>
                    <dt className="text-faint">{k}</dt>
                    <dd className="num text-lg">{v}</dd>
                  </div>
                ))}
              </dl>
              <p className="mt-3 text-sm text-mute">The random control uses an error of the same length as the SAE’s error at every position, so the only difference between the two arms is the error’s direction.</p>
            </div>
            <Provenance r={r} />
          </div>
          {r.warnings.length > 0 && (
            <Callout tone="warn">
              {r.warnings.map((w) => (
                <p key={w}>{w}</p>
              ))}
            </Callout>
          )}
        </div>
      )}
    </Section>
  );
}

function Verdict({ r }: { r: SpliceResult }) {
  const ratio = r.prompt.ratio_delta_ce;
  const s = r.prompt.sae.kl_mean;
  const k = r.prompt.random.kl_mean;
  const worse = s > k.max ? 'more than every random draw' : s < k.min ? 'less than every random draw' : 'within the range of the random draws';
  return (
    <div className="space-y-2">
      <p>
        Across the whole prompt the SAE moves GPT-2’s predictions by KL <span className="num text-sae">{fmt(s, 4)}</span>: {worse} (
        <span className="num text-rand">{fmt(k.min, 4)}–{fmt(k.max, 4)}</span>).
      </p>
      <p className="text-sm text-mute">
        {ratio === null
          ? 'The random error barely changes the loss on this prompt, so the SAE/random damage ratio is not defined here.'
          : <>Damage ratio ΔCE<sub>SAE</sub> / ΔCE<sub>random</sub> = <span className="num text-fg">{fmt(ratio, 2)}</span>. Above 1 means the SAE’s error is aimed at things the model uses.</>}{' '}
        One prompt is noisy; the band below shows how typical it is.
      </p>
    </div>
  );
}

function Provenance({ r }: { r: SpliceResult }) {
  const p = r.provenance;
  const items: [string, string][] = [
    ['Checkpoint', r.checkpoint.path],
    ['SHA-256', shortHash(r.checkpoint.sha256)],
    ['Hook', String(p.hook).replace('{L}', String(r.layer))],
    ['Identity max |Δ log p|', fmt(r.controls.identity_max_abs_logprob_diff, 2)],
    ['Random seed', String(r.controls.random_seed)],
    ['Code hash', shortHash(String(p.code_hash))],
    ['Verified', r.verification?.generated_utc ?? '—'],
    ['Compute', `${p.device} · ${p.elapsed_ms} ms`],
  ];
  return (
    <div className="card p-5">
      <p className="eyebrow mb-3">Provenance</p>
      <dl className="grid gap-1.5 text-sm">
        {items.map(([k, v]) => (
          <div key={k} className="grid grid-cols-[10rem_1fr] gap-3">
            <dt className="text-faint">{k}</dt>
            <dd className="num break-all text-mute">{v}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
