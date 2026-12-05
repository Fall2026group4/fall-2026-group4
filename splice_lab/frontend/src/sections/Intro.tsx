// §1 The research question, what an SAE is, what splicing means and the four properties.
const PROPS = [
  {
    k: 'Reconstruction',
    q: 'Is the rebuilt activation close to the real one?',
    m: 'Explained variance, NMSE, L0 (active latents).',
  },
  {
    k: 'Information',
    q: 'Can a reader still find what the model knows (truth, persona)?',
    m: 'Probe AUROC gap: frozen readers and readers re-fitted on the reconstruction.',
  },
  {
    k: 'Behaviour',
    q: 'Does the model still predict the same next tokens?',
    m: 'KL divergence over all 50,257 tokens, ΔCE, top-1 agreement. Compared with random error of the same size.',
  },
  {
    k: 'Causal',
    q: 'Does the rebuilt activation still carry the effect of an instruction?',
    m: 'Share of the persona effect carried by the reconstruction, T_rec / T_full.',
  },
];

function SpliceDiagram() {
  // A literal picture of the intervention: the residual stream is cut at layer L, x goes through the SAE, x̂ continues.
  return (
    <svg viewBox="0 0 760 150" role="img" aria-labelledby="dg-t" className="w-full">
      <title id="dg-t">Splicing: GPT-2 runs normally up to layer L, the activation x is replaced by the SAE reconstruction x̂, and the remaining layers run on x̂.</title>
      <g fontFamily="JetBrains Mono, monospace" fontSize="12.5" fill="#a7a7b2">
        <text x="0" y="80">tokens</text>
        <line x1="58" y1="76" x2="96" y2="76" stroke="#3a3a44" strokeWidth="2" />
        {[0, 1, 2].map((i) => (
          <rect key={i} x={98 + i * 46} y="52" width="36" height="48" rx="5" fill="#19191e" stroke="#3a3a44" />
        ))}
        <text x="122" y="122">layers 0…L−1</text>
        <line x1="236" y1="76" x2="290" y2="76" stroke="#3a3a44" strokeWidth="2" />
        <text x="252" y="66" fill="#ededf0">x</text>
        <rect x="292" y="34" width="176" height="84" rx="8" fill="none" stroke="#c8f560" strokeDasharray="5 4" />
        <text x="300" y="28" fill="#c8f560">SAE at layer L</text>
        <text x="306" y="70" fill="#ededf0">encode → sparse</text>
        <text x="306" y="92" fill="#ededf0">latents → decode</text>
        <line x1="470" y1="76" x2="526" y2="76" stroke="#c8f560" strokeWidth="2" />
        <text x="490" y="66" fill="#c8f560">x̂</text>
        {[0, 1, 2].map((i) => (
          <rect key={i} x={528 + i * 46} y="52" width="36" height="48" rx="5" fill="#19191e" stroke="#3a3a44" />
        ))}
        <text x="548" y="122">layers L…11</text>
        <line x1="666" y1="76" x2="700" y2="76" stroke="#3a3a44" strokeWidth="2" />
        <text x="704" y="72" fill="#ededf0">next</text>
        <text x="704" y="88" fill="#ededf0">token</text>
      </g>
    </svg>
  );
}

export function Intro() {
  return (
    <section id="question" className="pb-16 pt-14">
      <p className="eyebrow mb-4">SAE faithfulness · GPT-2 Small · Gemma-2-2B</p>
      <h1 className="max-w-[24ch] text-3xl font-semibold">
        Does reconstructing an LLM’s internal activations faithfully preserve its information, behaviour and causal effects?
      </h1>
      <div className="mt-8 grid gap-10 lg:grid-cols-[1fr_1.1fr]">
        <div className="max-w-prose space-y-4 text-mute">
          <p>
            A <span className="text-fg">sparse autoencoder (SAE)</span> rewrites a model’s internal activation as a short list of active
            “features” and then rebuilds the activation from them. Interpretability work reads those features as an explanation of
            what the model is doing. That explanation is only trustworthy if the rebuilt activation is a faithful stand-in for the
            real one.
          </p>
          <p>
            We test that directly. We <span className="text-fg">splice</span> the reconstruction back into GPT-2 at one layer, let the
            rest of the model run on it, and ask four separate questions. A good score on one question does not imply a good score on
            another; that is the main finding.
          </p>
        </div>
        <div className="card p-5">
          <SpliceDiagram />
        </div>
      </div>
      <ol className="mt-10 grid gap-px overflow-hidden rounded-lg border border-line bg-line sm:grid-cols-2 lg:grid-cols-4">
        {PROPS.map((p, i) => (
          <li key={p.k} className="bg-bg p-5">
            <p className="num text-xs text-faint">0{i + 1}</p>
            <h3 className="mt-1 text-lg font-semibold">{p.k}</h3>
            <p className="mt-2 text-fg">{p.q}</p>
            <p className="mt-2 text-sm text-mute">{p.m}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}
