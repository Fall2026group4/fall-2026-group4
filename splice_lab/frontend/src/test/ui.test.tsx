import { render, screen } from '@testing-library/react';
import { EvidenceChip, Num, SourceChip } from '../components/ui';
import { fmt, tok } from '../lib/format';
import research from '../../../data/research.json';
import type { Research } from '../lib/types';

describe('formatting', () => {
  it('never prints a number for missing values', () => {
    expect(fmt(null)).toBe('—');
    expect(fmt(Number.NaN)).toBe('—');
    expect(fmt(0.12345)).toBe('0.123');
  });
  it('shows token whitespace explicitly', () => {
    expect(tok(' Paris')).toBe('␣Paris');
    expect(tok('\n')).toBe('⏎');
  });
});

describe('components', () => {
  it('Num says "Not measured" instead of inventing a value', () => {
    render(<Num x={undefined} />);
    expect(screen.getByText('Not measured')).toBeInTheDocument();
  });
  it('labels evidence and data source', () => {
    render(<><EvidenceChip ev="confirmed test" /><SourceChip mode="recorded" /><SourceChip mode="precomputed" /></>);
    expect(screen.getByText('Confirmed test')).toBeInTheDocument();
    expect(screen.getByText('Recorded')).toBeInTheDocument();
    expect(screen.getByText('Precomputed')).toBeInTheDocument();
  });
});

describe('verified export', () => {
  const r = research as unknown as Research;
  it('every exported value carries an evidence label and a hashed source file', () => {
    const walk = (o: unknown): void => {
      if (o && typeof o === 'object') {
        const v = o as Record<string, unknown>;
        if ('v' in v && 'ev' in v) {
          expect(typeof v.src).toBe('string');
          expect(Object.keys(r.sources)).toContain(v.src);
        }
        Object.values(v).forEach(walk);
      }
    };
    walk(r.layers);
    walk(r.gemma);
  });
  it('validation findings are never labelled as test results', () => {
    for (const m of r.methods) for (const row of m.rows) if (m.id === 'method_a' || m.id === 'output_kl') expect(row.ev).toBe('validation');
  });
});
