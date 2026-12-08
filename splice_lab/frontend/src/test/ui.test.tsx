import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { App } from '../App';
import { pct, pp, small, tok } from '../lib/format';
import type { Generation, Health, Metrics, Prediction } from '../lib/types';
import { recorded } from '../lib/recordings';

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

const GREEDY_D = { method: 'greedy' as const, temperature: 1, top_k: 0, top_p: 1, repetition_penalty: 1, seed: 0 };
const SAMPLE_D = { method: 'sample' as const, temperature: 0.7, top_k: 0, top_p: 0.9, repetition_penalty: 1, seed: 0 };
const PRESETS = { greedy: { label: 'Greedy', ...GREEDY_D }, sample: { label: 'Top-p 0.9, temperature 0.7', ...SAMPLE_D } };
const heldout = (top1: number) => ({ top1_agreement: top1, n_predictions: 12600, l0: 130, data: 'OWT', ev: 'validation' });
const health = (status: 'ready' | 'loading' = 'ready', verified = true, genVerified = true): Health => ({
  verified,
  max_chars: 4000,
  generation: { verified: genVerified, lengths: [64, 128, 256], limits: { gpt2: 127, gemma: 1023 }, presets: PRESETS },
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

// ------------------------------------------------------------------------------------------- paragraph mode
const tf = (kl: number) => ({ n_positions: 3, kl, kl_first: kl, top1_agreement: 0.6667, nll_increase: 0.25, cosine: 0.93, normalized_error: 0.12, l0: 128 });
const generation = (model: 'gpt2' | 'gemma', n: number, cut = false): Generation => ({
  model, n_prompt: 5, requested: n, budget: cut ? 3 : n, context_cut: cut, limit: model === 'gpt2' ? 127 : 1023, decoding: 'greedy',
  streams: {
    original: { text: ' floor of the room', n_generated: 4, stop: 'length', identical_prefix: 4, identical_all: true, repeated_4gram_rate: 0 },
    ...(model === 'gpt2'
      ? { relu: { text: ' floor of a house', n_generated: 4, stop: 'length', identical_prefix: 2, identical_all: false, repeated_4gram_rate: 0 },
          topk: { text: ' floor of the room', n_generated: 4, stop: 'length', identical_prefix: 4, identical_all: true, repeated_4gram_rate: 0 } }
      : {}),
    jumprelu: { text: ' mat.', n_generated: 2, stop: 'eos', identical_prefix: 0, identical_all: false, repeated_4gram_rate: null },
  },
  teacher_forced: model === 'gpt2' ? { relu: tf(0.2), topk: tf(0.1), jumprelu: tf(0.05) } : { jumprelu: tf(0.3) },
  timing: { prefill_ms: 80, decode_ms: 920, ms_per_token: 20, metrics_ms: 100 },
});

function sseBody(model: 'gpt2' | 'gemma', n: number, cut = false) {
  const g = generation(model, n, cut);
  const names = Object.keys(g.streams);
  const ev = (k: string, d: unknown) => `event: ${k}\ndata: ${JSON.stringify(d)}\n\n`;
  let out = ev('start', { n_prompt: 5, budget: g.budget, requested: n, context_cut: cut, streams: names, prefill_ms: 80 });
  out += ev('step', { i: 0, deltas: Object.fromEntries(names.map((k) => [k, { at: 0, text: g.streams[k as 'original']!.text.slice(0, 3) }])) });
  out += ev('step', { i: 1, deltas: Object.fromEntries(names.map((k) => [k, { at: 3, text: g.streams[k as 'original']!.text.slice(3) }])) });
  return out + ev('done', g);
}

function mockGen(h: Health = health(), opts: { fail?: boolean; cut?: boolean } = {}) {
  const gens: { model: string; text: string; max_new: number; decoding?: unknown }[] = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    if (url === '/api/health') return new Response(JSON.stringify(h));
    const body = JSON.parse(String(init?.body));
    if (url === '/api/generate') {
      gens.push(body);
      if (opts.fail) throw new TypeError('network');
      return new Response(sseBody(body.model, body.max_new, opts.cut), { headers: { 'Content-Type': 'text/event-stream' } });
    }
    return new Response(JSON.stringify(prediction(body.model, body.text)));
  }));
  return gens;
}

async function toParagraph() {
  render(<App />);
  await screen.findAllByTestId('top-token');
  await act(async () => { fireEvent.click(within(screen.getByTestId('mode')).getByText('Full paragraph')); });
}

describe('paragraph mode', () => {
  it('toggle shows 64/128/256 and Generate, and does not start a generation by itself', async () => {
    const gens = mockGen();
    await toParagraph();
    expect(within(screen.getByTestId('length')).getAllByRole('radio').map((b) => b.textContent)).toEqual(['64', '128', '256']);
    expect(screen.getByTestId('predict')).toHaveTextContent('Generate');
    expect(gens).toHaveLength(0);
    await act(async () => { fireEvent.click(within(screen.getByTestId('mode')).getByText('Next token')); });
    expect(screen.getByTestId('predict')).toHaveTextContent('Predict');
    expect(screen.getAllByTestId('top-token')).toHaveLength(3);
  });

  it('generates, streams the paragraphs into the cards and shows both metric groups', async () => {
    const gens = mockGen();
    await toParagraph();
    await act(async () => { fireEvent.click(within(screen.getByTestId('length')).getByText('64')); });
    await act(async () => { fireEvent.click(screen.getByTestId('predict')); });
    await waitFor(() => expect(screen.getByTestId('seq-cell-kl-topk')).toHaveTextContent('0.1'));
    expect(gens.at(-1)).toEqual({ model: 'gpt2', text: 'The cat sat on the', max_new: 64, decoding: SAMPLE_D });
    expect(screen.getByTestId('decoding-note')).toHaveTextContent('sampled (top-p 0.9, temperature 0.7), seed 0, with the same random numbers for every model');
    expect(screen.getByTestId('reference-text')).toHaveTextContent('The cat sat on the floor of the room');
    expect(within(screen.getByTestId('gen-panel-relu')).getByTestId('gen-text')).toHaveTextContent('The cat sat on the floor of a house');
    expect(within(screen.getByTestId('gen-panel-relu')).getByTestId('gen-meta')).toHaveTextContent('Same for 2 tokens');
    expect(within(screen.getByTestId('gen-panel-topk')).getByTestId('gen-meta')).toHaveTextContent('Same as original');
    expect(screen.getByTestId('seq-cell-prefix-relu')).toHaveTextContent('2 / 4');
    expect(screen.getByTestId('seq-cell-top1-jumprelu')).toHaveTextContent('66.7%');
    expect(screen.getByTestId('seq-cell-nll-relu')).toHaveTextContent('0.25');
    expect(screen.getByTestId('group-free')).toHaveTextContent('Free-running');
    expect(screen.getByTestId('group-tf')).toHaveTextContent('Teacher-forced on the original paragraph');
    expect(screen.getByTestId('status')).toHaveTextContent('64 new tokens · 1.0 s');
    expect(screen.queryByTestId('recorded')).toBeNull();
  });

  it('Gemma: ReLU and TopK cards unavailable; EOS shown', async () => {
    mockGen();
    await toParagraph();
    await act(async () => { fireEvent.click(screen.getAllByRole('tab')[1]); });
    await act(async () => { fireEvent.click(screen.getByTestId('predict')); });
    await waitFor(() => expect(screen.getByTestId('seq-cell-kl-jumprelu')).toHaveTextContent('0.3'));
    expect(screen.getAllByTestId('unavailable')).toHaveLength(2);
    expect(screen.getByTestId('seq-cell-kl-relu')).toHaveTextContent('—');
    expect(screen.getByTestId('gen-panel-jumprelu')).toHaveTextContent('2 tokens · end of text');
  });

  it('reports a context cut', async () => {
    mockGen(health(), { cut: true });
    await toParagraph();
    await act(async () => { fireEvent.click(screen.getByTestId('predict')); });
    await waitFor(() => expect(screen.getByTestId('status')).toHaveTextContent('3 of 128 new tokens · context limit'));
    expect(screen.getByTestId('status')).toHaveAttribute('title', expect.stringContaining('127 tokens (prompt + generated)'));
  });

  it('falls back to a labelled recording when live generation fails', async () => {
    mockGen(health(), { fail: true });
    await toParagraph();
    await act(async () => { fireEvent.click(screen.getByTestId('predict')); });
    const rec = recorded('gpt2', 'The cat sat on the', 128)!;
    await waitFor(() => expect(screen.getByTestId('recorded')).toHaveTextContent('Recorded output (not live, greedy)'));
    expect(screen.getByTestId('reference-text')).toHaveTextContent(rec.streams.original!.text.replace(/\s+/g, ' ').trim().slice(0, 40));
    expect(screen.getByTestId('error')).toHaveTextContent('Showing a recorded output instead');
  });

  it('without verified generation, only recorded prompts can be shown', async () => {
    const gens = mockGen(health('ready', true, false));
    await toParagraph();
    expect(screen.getByTestId('status')).toHaveTextContent('Generation is not verified');
    await act(async () => { fireEvent.click(screen.getByTestId('predict')); });
    expect(gens).toHaveLength(0);
    expect(await screen.findByTestId('recorded')).toBeInTheDocument();
    fireEvent.change(screen.getByTestId('input'), { target: { value: 'An unrecorded prompt' } });
    expect(screen.getByTestId('predict')).toBeDisabled();
  });

  it('decoding: the study default is sampled; Greedy is deterministic; a new seed resamples with the same settings', async () => {
    const gens = mockGen();
    await toParagraph();
    const dec = screen.getByTestId('decoding');
    expect(within(dec).getByText('Sampled')).toHaveAttribute('aria-checked', 'true');
    await act(async () => { fireEvent.click(screen.getByTestId('seed')); });
    await waitFor(() => expect(gens).toHaveLength(1));
    expect(gens[0].decoding).toEqual({ ...SAMPLE_D, seed: 1 });
    await waitFor(() => expect(screen.getByTestId('seq-cell-kl-topk')).toHaveTextContent('0.1'));
    await act(async () => { fireEvent.click(within(dec).getByText('Greedy')); });
    expect(screen.queryByTestId('seed')).toBeNull();
    expect(screen.getByTestId('status')).toHaveTextContent('Enter to generate');            // result is stale
    await act(async () => { fireEvent.click(screen.getByTestId('predict')); });
    await waitFor(() => expect(gens).toHaveLength(2));
    expect(gens[1].decoding).toEqual(GREEDY_D);
    await waitFor(() => expect(screen.getByTestId('decoding-note')).toHaveTextContent('Decoding: greedy, identical for every model'));
  });

  it('without a study preset only greedy is offered', async () => {
    const h = health();
    h.generation = { ...h.generation!, presets: { greedy: PRESETS.greedy } };
    const gens = mockGen(h);
    await toParagraph();
    expect(screen.queryByTestId('decoding')).toBeNull();
    await act(async () => { fireEvent.click(screen.getByTestId('predict')); });
    await waitFor(() => expect(gens).toHaveLength(1));
    expect(gens[0].decoding).toEqual(GREEDY_D);
  });
});
