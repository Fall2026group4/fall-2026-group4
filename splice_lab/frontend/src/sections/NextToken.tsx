import { Section } from '../components/ui';
import { examples, pct, tok } from '../lib/format';
import type { Example, TokenP } from '../lib/types';

/** Top tokens with probability bars on an absolute 0–100 % scale (no rescaling, so small changes look small). */
function Prediction({ title, tokens, accent }: { title: string; tokens: TokenP[]; accent: boolean }) {
  const [top, ...rest] = tokens;
  return (
    <div>
      <p className="text-xs text-faint">{title}</p>
      <p className="mt-1 flex items-baseline justify-between gap-3">
        <span className={`truncate text-xl font-semibold ${accent ? 'text-sae' : ''}`} data-testid="top-token">{tok(top.token)}</span>
        <span className="num text-mute">{pct(top.p)}</span>
      </p>
      <ul className="mt-3 grid gap-1.5">
        {[top, ...rest].map((t, i) => (
          <li key={i} className="grid grid-cols-[6.5rem_1fr_3.5rem] items-center gap-2 text-sm">
            <span className={`truncate font-mono ${i === 0 ? 'text-fg' : 'text-mute'}`}>{tok(t.token)}</span>
            <span className="h-1.5 rounded-full bg-s2" aria-hidden>
              <span className={`block h-1.5 rounded-full ${accent ? 'bg-sae' : 'bg-orig'}`} style={{ width: `${Math.max(100 * t.p, 0.5)}%` }} />
            </span>
            <span className="num text-right text-xs text-mute">{pct(t.p)}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Card({ e }: { e: Example }) {
  return (
    <article className="rounded-lg border border-line bg-s1 p-5" data-testid="example">
      <div className="flex items-start justify-between gap-4">
        <p className="text-fg">
          {e.prompt} <span className="text-faint">…</span>
        </p>
        <span className={`shrink-0 text-xs ${e.same_top_token ? 'text-good' : 'text-bad'}`}>{e.same_top_token ? 'Same prediction' : 'Prediction changed'}</span>
      </div>
      <div className="mt-4 grid gap-6 sm:grid-cols-2">
        <Prediction title="Without SAE" tokens={e.without_sae} accent={false} />
        <Prediction title="With SAE" tokens={e.with_sae} accent />
      </div>
    </article>
  );
}

export function NextToken() {
  const s = examples.sae;
  const same = examples.examples.filter((e) => e.same_top_token);
  const changed = examples.examples.filter((e) => !e.same_top_token);
  return (
    <Section id="next-token" title="Next-token prediction">
      <div className="grid max-w-prose gap-3 text-mute">
        <p>
          Each prompt is given to GPT-2 Small twice: once unchanged, and once with the layer-{s.layer} activation replaced by the SAE’s
          reconstruction at every token. Below are the model’s five most likely next tokens in both cases.
        </p>
        <p>
          On these {examples.examples.length} prompts the top token stays the same {same.length} times and changes {changed.length} times. On{' '}
          {examples.reference.n_predictions.toLocaleString('en-US')} predictions on held-out web text, this SAE keeps GPT-2’s top token{' '}
          <span className="num text-fg">{pct(examples.reference.top1_agreement)}</span> of the time.
        </p>
      </div>
      <p className="mt-4 text-sm text-faint">
        SAE: our TopK SAE at GPT-2 layer {s.layer} (<span className="break-all font-mono">{examples.hook}</span>), {s.width.toLocaleString('en-US')} features,{' '}
        {s.k} active per token, seed {s.seed}. All prompts are shown; none were removed.
      </p>

      <h3 className="mt-10 text-lg font-semibold">Prediction preserved <span className="num text-faint">({same.length})</span></h3>
      <div className="mt-4 grid gap-4 lg:grid-cols-2">{same.map((e) => <Card key={e.prompt} e={e} />)}</div>

      <h3 className="mt-10 text-lg font-semibold">Prediction changed <span className="num text-faint">({changed.length})</span></h3>
      <div className="mt-4 grid gap-4 lg:grid-cols-2">{changed.map((e) => <Card key={e.prompt} e={e} />)}</div>

      <p className="mt-6 max-w-prose text-sm text-faint">
        Every probability was computed with the research splicing code and recomputed independently (Hugging Face GPT-2 and a separate SAE
        implementation); the two agree to within {examples.check.max_abs_prob_diff.toExponential(0)}. A few hand-written prompts are an
        illustration, not a measurement: the held-out figure above is the evidence.
      </p>
    </Section>
  );
}
