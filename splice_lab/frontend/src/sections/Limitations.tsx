import { Section } from '../components/ui';

const ITEMS = [
  'Most results are validation findings; only results marked as confirmed passed a single pre-registered run on held-out test data.',
  'Sparsity was matched on web text only. On truth and persona prompts the architectures use different numbers of features, so they are not ranked on those tasks.',
  'Three seeds per setting: differences smaller than the minimum detectable effect are reported as “no clear change”.',
  'The truth-subspace penalty improved truth retention on familiar data but did not replicate on fresh, held-out cities.',
  'Whether the model’s behaviour runs through the SAE features is inconclusive: a random-decoder control also passed the mediation test.',
  'Gemma-2-2B uses a different, public SAE family and is not compared directly with GPT-2.',
  'The next-token examples use one SAE and twelve short prompts; they illustrate the measurement and are not themselves evidence.',
];

export function Limitations() {
  return (
    <Section id="limitations" title="Limitations">
      <ul className="grid max-w-prose list-disc gap-2 pl-5 text-mute">
        {ITEMS.map((t) => <li key={t}>{t}</li>)}
      </ul>
    </Section>
  );
}
