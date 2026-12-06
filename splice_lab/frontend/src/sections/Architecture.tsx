import diagram from '../assets/architecture.svg';
import { Section } from '../components/ui';

export function Architecture() {
  return (
    <Section id="architecture" title="Architecture">
      <p className="mb-6 max-w-prose text-mute">
        The SAE is trained on activations of a frozen model. Its reconstruction is spliced back in at one layer, and the original and
        reconstructed pathways are compared on four properties.
      </p>
      {/* The figure may extend beyond the text column (up to 1600 px) so the diagram text stays readable. */}
      <figure className="relative left-1/2 w-[min(100vw-3rem,1600px)] -translate-x-1/2">
        <a href={diagram} target="_blank" rel="noreferrer" title="Open the diagram at full size" className="block">
          <img
            src={diagram}
            alt="SAE faithfulness architecture: input tokens pass through the frozen LLM to the layer-ℓ residual stream x. The original pathway continues unchanged to the output p. The reconstructed pathway encodes x into sparse latents z and decodes them to x̂, which replaces x before the remaining layers, giving p̂. The two pathways are compared on reconstruction, information preservation, behavioural preservation and causal preservation."
            className="w-full rounded-lg border border-line"
          />
        </a>
        <figcaption className="mx-auto mt-3 max-w-page text-sm text-faint">
          Source: <span className="break-all font-mono">architecture/diagrams/sae_faithfulness_architecture.drawio</span>. Click to open at full size.
        </figcaption>
      </figure>
    </Section>
  );
}
