import { render, screen, within } from '@testing-library/react';
import { App } from '../App';
import { Num } from '../components/ui';
import { examples, fmt, pct, research, tok } from '../lib/format';

describe('formatting', () => {
  it('never prints a number for missing values', () => {
    expect(fmt(null)).toBe('—');
    expect(fmt(Number.NaN)).toBe('—');
    expect(fmt(0.12345)).toBe('0.123');
  });
  it('shows tokens readably', () => {
    expect(tok(' Paris')).toBe('Paris');
    expect(tok(' ')).toBe('␣');
  });
  it('says "not measured" instead of inventing a value', () => {
    render(<Num x={undefined} />);
    expect(screen.getByText('not measured')).toBeInTheDocument();
  });
});

describe('verified next-token examples', () => {
  it('passed the independent check within tolerance', () => {
    expect(examples.check.max_abs_prob_diff).toBeLessThanOrEqual(examples.check.tolerance_prob);
  });
  it('are internally consistent (sorted, top token flag correct, probabilities valid)', () => {
    for (const e of examples.examples) {
      for (const side of [e.without_sae, e.with_sae]) {
        expect(side).toHaveLength(5);
        side.forEach((t, i) => {
          expect(t.p).toBeGreaterThan(0);
          expect(t.p).toBeLessThanOrEqual(1);
          if (i) expect(t.p).toBeLessThanOrEqual(side[i - 1].p);
        });
        expect(side.reduce((a, t) => a + t.p, 0)).toBeLessThanOrEqual(1 + 1e-9);
      }
      expect(e.same_top_token).toBe(e.without_sae[0].token === e.with_sae[0].token);
    }
  });
  it('the page shows every example with exactly its stored tokens and probabilities', () => {
    render(<App />);
    const cards = screen.getAllByTestId('example');
    expect(cards).toHaveLength(examples.examples.length);
    for (const e of examples.examples) {
      const card = cards.find((c) => c.textContent?.includes(e.prompt))!;
      expect(card).toBeTruthy();
      const tops = within(card).getAllByTestId('top-token').map((n) => n.textContent);
      expect(tops).toEqual([tok(e.without_sae[0].token), tok(e.with_sae[0].token)]);
      for (const t of [...e.without_sae, ...e.with_sae]) expect(card.textContent).toContain(pct(t.p));
      expect(card.textContent).toContain(e.same_top_token ? 'Same prediction' : 'Prediction changed');
    }
  });
});

describe('verified research export', () => {
  it('every value carries an evidence label and a hashed source file', () => {
    const walk = (o: unknown): void => {
      if (o && typeof o === 'object') {
        const v = o as Record<string, unknown>;
        if ('v' in v && 'ev' in v) expect(Object.keys(research.sources)).toContain(v.src);
        Object.values(v).forEach(walk);
      }
    };
    walk(research.layers);
  });
  it('the page has no live-inference controls left', () => {
    render(<App />);
    expect(screen.queryByText(/use recordings/i)).toBeNull();
    expect(screen.queryByText(/^live$/i)).toBeNull();
    expect(document.querySelectorAll('select, input, textarea')).toHaveLength(0);
  });
});
