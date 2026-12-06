export function Overview() {
  return (
    <section id="overview" className="scroll-mt-16 pb-14 pt-16">
      <p className="mb-3 text-sm text-faint">GWU DATS 6501 capstone · Fall 2026 · Group 4</p>
      <h1 className="max-w-4xl text-3xl font-semibold">Evaluating the faithfulness of sparse autoencoders in large language models</h1>
      <div className="mt-6 grid max-w-prose gap-4 text-mute">
        <p>
          A sparse autoencoder (SAE) rewrites a language model’s internal activation as a small set of active features and then rebuilds the
          activation from them. Interpretability work reads those features as an explanation of the model, which is only justified if the
          rebuilt activation is a faithful stand-in for the original.
        </p>
        <p>
          We test this directly: we put the SAE’s reconstruction back into the frozen model and check four things: how close the
          reconstruction is, whether truth-related information can still be read from it, whether the model still predicts the same next
          tokens, and whether it still carries the causal effect of an intervention.
        </p>
        <p className="text-fg">
          Main finding: good reconstruction goes together with preserved predictions, but it does not guarantee that truth information or
          causal effects are preserved. Faithfulness has to be checked property by property.
        </p>
      </div>
      <p className="mt-6 text-sm text-faint">
        Models: GPT-2 Small (SAEs trained by us on OpenWebText) and Gemma-2-2B (public Gemma Scope SAEs). Data: OpenWebText, Geometry of Truth,
        RepE honesty prompts.
      </p>
    </section>
  );
}
