import { fireEvent, render, screen, within } from '@testing-library/react';
import { App } from '../App';
import { MODELS, pct, pp, tok } from '../lib/data';

describe('formatting', () => {
  it('shows tokens readably', () => {
    expect(tok(' Paris')).toBe('Paris');
    expect(tok(' ')).toBe('␣');
    expect(tok('\n')).toBe('⏎');
  });
  it('formats probabilities and signed changes', () => {
    expect(pct(0.4429)).toBe('44.3%');
    expect(pp(0.032)).toBe('+3.2');
    expect(pp(-0.12)).toBe('−12.0');
    expect(pp(-0.0001)).toBe('0.0');
  });
});

describe('verified data', () => {
  it.each(MODELS.map((m) => [m.label, m.demo] as const))('%s: checked, complete, labels consistent', (_, d) => {
    expect(d.check.max_abs_prob_diff).toBeLessThanOrEqual(d.check.tolerance_prob);
    expect(d.examples).toHaveLength(16);
    for (const e of d.examples) {
      expect(e.same_top_token).toBe(e.without_sae[0].token === e.with_sae[0].token);
      expect(e.without_sae).toHaveLength(5);
      expect(e.with_sae).toHaveLength(5);
      for (const t of [...e.without_sae, ...e.with_sae]) expect(e.union.some((u) => u.token === t.token)).toBe(true);
    }
  });
  it('uses the same prompts for both models', () => {
    expect(MODELS[0].demo.examples.map((e) => e.prompt)).toEqual(MODELS[1].demo.examples.map((e) => e.prompt));
  });
  it('includes preserved and changed predictions', () => {
    for (const m of MODELS) {
      const same = m.demo.examples.filter((e) => e.same_top_token).length;
      expect(same).toBeGreaterThan(0);
      expect(same).toBeLessThan(m.demo.examples.length);
    }
  });
});

describe('page', () => {
  const tops = () => screen.getAllByTestId('top-token').map((n) => n.textContent);

  it('has exactly two model tabs and no other controls', () => {
    render(<App />);
    expect(screen.getAllByRole('tab').map((t) => t.textContent)).toEqual(['GPT-2 Small', 'Gemma-2-2B']);
    expect(document.querySelectorAll('select, input, textarea')).toHaveLength(0);
    expect(document.body.textContent).not.toMatch(/\bLIVE\b|seed|checkpoint|recording/i);
  });

  it('shows the selected prompt without and with the SAE, exactly as in the data', () => {
    render(<App />);
    for (const [mi, m] of MODELS.entries()) {
      fireEvent.click(screen.getAllByRole('tab')[mi]);
      m.demo.examples.forEach((e, i) => {
        fireEvent.click(screen.getAllByTestId('prompt')[i]);
        expect(tops()).toEqual([tok(e.without_sae[0].token), tok(e.with_sae[0].token)]);
        const w = within(screen.getByTestId('panel-without'));
        const s = within(screen.getByTestId('panel-with'));
        e.without_sae.forEach((t) => expect(w.getAllByText(pct(t.p)).length).toBeGreaterThan(0));
        e.with_sae.forEach((t) => expect(s.getAllByText(pct(t.p)).length).toBeGreaterThan(0));
        expect(screen.getAllByTestId('shift-row')).toHaveLength(e.union.length);
      });
    }
  });

  it('keeps the selected prompt when switching models', () => {
    render(<App />);
    fireEvent.click(screen.getAllByTestId('prompt')[9]);
    fireEvent.click(screen.getAllByRole('tab')[1]);
    expect(screen.getByTestId('prompt-text').textContent).toContain(MODELS[1].demo.examples[9].prompt);
    expect(screen.getAllByTestId('prompt')[9]).toHaveAttribute('aria-pressed', 'true');
  });
});
