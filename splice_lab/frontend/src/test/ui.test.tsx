import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { App } from '../App';
import { pct, pp, small, tok } from '../lib/format';
import type { Health, Metrics, Prediction } from '../lib/types';

describe('formatting', () => {
  it('shows tokens readably', () => {
    expect(tok(' Paris')).toBe('Paris');
    expect(tok(' ')).toBe('␣');
    expect(tok('\n')).toBe('⏎');
  });
  it('formats probabilities, signed changes and small values', () => {
    expect(pct(0.4429)).toBe('44.3%');
    expect(pp(0.032)).toBe('+3.2');
    expect(pp(-0.12)).toBe('−12.0');
    expect(pp(0.0004)).toBe('+0.04');
    expect(pp(-0.00001)).toBe('0.0');
    expect(small(0.18512)).toBe('0.185');
    expect(small(1.5)).toBe('1.5');
    expect(small(0.00042)).toBe('4.2×10⁻⁴');
    expect(small(0)).toBe('0');
  });
});

const heldout = (top1: number) => ({ top1_agreement: top1, n_predictions: 12600, l0: 130, data: 'OWT', ev: 'validation' });
const health = (status: 'ready' | 'loading' = 'ready', verified = true): Health => ({
  verified,
  max_chars: 4000,
  models: {
    gpt2: { label: 'GPT-2 Small', max_tokens: 127, status, saes: [
      { arch: 'relu', available: true, width: 3072, layer: 8, heldout: heldout(0.7222) },
      { arch: 'topk', available: true, width: 3072, layer: 8, heldout: heldout(0.7817) },
      { arch: 'jumprelu', available: true, width: 3072, layer: 8, heldout: heldout(0.7785) }] },
    gemma: { label: 'Gemma-2-2B', max_tokens: 1023, status, saes: [
      { arch: 'relu', available: false, reason: 'none' },
      { arch: 'topk', available: false, reason: 'none' },
      { arch: 'jumprelu', available: true, width: 16384, layer: 12, heldout: heldout(0.8567) }] },
  },
});

const top = (first: string) => [{ token: first, p: 0.1246 }, { token: ' table', p: 0.0837 }, { token: ' roof', p: 0.0494 }, { token: ' bed', p: 0.0442 }, { token: ' chair', p: 0.042 }];
const metrics = (same: boolean, kl: number): Metrics => ({ kl, same_top_token: same, confidence_change: -0.0541, cosine: 0.9123, normalized_error: 0.1734, l0: 131.25 });
const prediction = (model: 'gpt2' | 'gemma', text: string): Prediction => ({
  model,
  n_tokens: text.split(' ').length,
  tokens: text.split(' '),
  original_top: { token: ' window', p: 0.2 },
  saes: model === 'gpt2'
    ? [{ arch: 'relu', available: true, top: top(' floor'), metrics: metrics(false, 0.12) },
       { arch: 'topk', available: true, top: top(' window'), metrics: metrics(true, 0.00042) },
       { arch: 'jumprelu', available: true, top: top(' window'), metrics: metrics(true, 0.05) }]
    : [{ arch: 'relu', available: false, reason: 'none' }, { arch: 'topk', available: false, reason: 'none' },
       { arch: 'jumprelu', available: true, top: top(' floor'), metrics: metrics(false, 0.3) }],
  elapsed_ms: 101,
});

function mockApi(h: Health = health()) {
  const calls: { model: string; text: string }[] = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    if (url === '/api/health') return new Response(JSON.stringify(h));
    const body = JSON.parse(String(init?.body));
    calls.push(body);
    if (!body.text.trim()) return new Response(JSON.stringify({ detail: 'prompt is empty' }), { status: 422 });
    return new Response(JSON.stringify(prediction(body.model, body.text)));
  }));
  return calls;
}

afterEach(() => vi.unstubAllGlobals());

describe('playground', () => {
  it('has two model tabs, an input, Predict and suggestions; no other controls', async () => {
    mockApi();
    render(<App />);
    expect(screen.getAllByRole('tab').map((t) => t.textContent)).toEqual(['GPT-2 Small', 'Gemma-2-2B']);
    expect(screen.getByTestId('input')).toBeInTheDocument();
    expect(screen.getByTestId('predict')).toBeInTheDocument();
    expect(screen.getAllByTestId('suggestion').length).toBeGreaterThanOrEqual(3);
    expect(document.querySelectorAll('select, input[type=checkbox], input[type=range]')).toHaveLength(0);
    await screen.findAllByTestId('top-token');
    expect(document.body.textContent).not.toMatch(/\bLIVE\b|seed|checkpoint|recording/i);
  });

  it('predicts the typed text on Enter and shows three SAE panels and the comparison', async () => {
    const calls = mockApi();
    render(<App />);
    await screen.findAllByTestId('top-token');
    const box = screen.getByTestId('input');
    fireEvent.change(box, { target: { value: 'My own prompt about the' } });
    await act(async () => { fireEvent.keyDown(box, { key: 'Enter' }); });
    await waitFor(() => expect(calls.at(-1)).toEqual({ model: 'gpt2', text: 'My own prompt about the' }));
    expect(screen.queryByTestId('panel-without')).toBeNull();
    expect(screen.getAllByTestId('top-token').map((n) => n.textContent)).toEqual(['floor', 'window', 'window']);
    expect(within(screen.getByTestId('panel-relu')).getAllByText('12.5%')).toHaveLength(2);
    expect(screen.getByTestId('original')).toHaveTextContent('window 20.0%');
    expect(screen.getByTestId('cell-same-relu')).toHaveTextContent('No');
    expect(screen.getByTestId('cell-same-topk')).toHaveTextContent('Yes');
    expect(screen.getByTestId('cell-conf-topk')).toHaveTextContent('−5.4 pp');
    expect(screen.getByTestId('cell-kl-topk')).toHaveTextContent('4.2×10⁻⁴');
    expect(screen.getByTestId('cell-cos-jumprelu')).toHaveTextContent('0.912');
    expect(screen.getByTestId('cell-err-jumprelu')).toHaveTextContent('0.173');
    expect(screen.getByTestId('cell-l0-relu')).toHaveTextContent('131.3');
    expect(screen.getByTestId('cell-heldout-relu')).toHaveTextContent('72.2%');
  });

  it('Shift+Enter does not submit', async () => {
    const calls = mockApi();
    render(<App />);
    await screen.findAllByTestId('top-token');
    const n = calls.length;
    fireEvent.keyDown(screen.getByTestId('input'), { key: 'Enter', shiftKey: true });
    expect(calls.length).toBe(n);
  });

  it('reruns the submitted prompt when switching model', async () => {
    const calls = mockApi();
    render(<App />);
    await screen.findAllByTestId('top-token');
    await act(async () => { fireEvent.click(screen.getAllByRole('tab')[1]); });
    await waitFor(() => expect(calls.at(-1)).toEqual({ model: 'gemma', text: 'The cat sat on the' }));
    expect(screen.getAllByTestId('unavailable').map((n) => n.textContent)).toEqual(['Not available for Gemma-2-2B', 'Not available for Gemma-2-2B']);
    expect(screen.getByTestId('cell-kl-relu')).toHaveTextContent('—');
    expect(screen.getByTestId('cell-heldout-topk')).toHaveTextContent('—');
    expect(screen.getByTestId('cell-heldout-jumprelu')).toHaveTextContent('85.7%');
    expect(screen.getAllByTestId('top-token').map((n) => n.textContent)).toEqual(['floor']);
  });

  it('shows API errors inline', async () => {
    mockApi();
    render(<App />);
    await screen.findAllByTestId('top-token');
    fireEvent.change(screen.getByTestId('input'), { target: { value: '   ' } });
    await act(async () => { fireEvent.click(screen.getByTestId('predict')); });
    expect(await screen.findByTestId('error')).toHaveTextContent('Type a prompt first.');
  });

  it('disables Predict while the model loads and when unverified', async () => {
    mockApi(health('loading'));
    const { unmount } = render(<App />);
    await waitFor(() => expect(screen.getByTestId('status')).toHaveTextContent('Loading GPT-2 Small…'));
    expect(screen.getByTestId('predict')).toBeDisabled();
    unmount();
    vi.unstubAllGlobals();
    mockApi(health('ready', false));
    render(<App />);
    await waitFor(() => expect(screen.getByTestId('status')).toHaveTextContent('not verified'));
    expect(screen.getByTestId('predict')).toBeDisabled();
  });
});
