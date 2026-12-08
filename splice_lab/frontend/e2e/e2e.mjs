// End-to-end browser test of the live playground (system Chrome through puppeteer-core), against the running API.
//   node e2e/e2e.mjs [baseUrl] [outDir]
// Checks: only the intended controls; three SAE panels (ReLU, TopK, JumpReLU) and no Without-SAE panel; typed prompts
// (Enter) and suggestions run live inference; every panel token, probability and comparison cell equals a direct
// /api/predict call for the same text; the GPT-2 TopK panel equals the verified recording; Gemma ReLU/TopK unavailable; tab switch reruns on the other model; repeated calls identical; input errors shown inline; no console
// errors or unexpected failed requests; no horizontal overflow at 1280 and 390 px. Paragraph mode: toggle and lengths,
// streamed text grows before completion, every card, the reference and every metric cell equal a direct /api/generate
// call, context cut and EOS reported, Stop, labelled recorded fallback when live generation fails. Writes screenshots.
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:5173';
const OUT = process.argv[3] ?? '../screenshots';
fs.mkdirSync(OUT, { recursive: true });
const load = (f) => JSON.parse(fs.readFileSync(new URL(`../../data/${f}`, import.meta.url)));
const REC = { gpt2: load('demo_gpt2.json'), gemma: load('demo_gemma.json') };
const CHROME = process.env.CHROME ?? '/usr/bin/google-chrome';
// E2E_PACE=1 (public deployment): space out predict and generate calls, from the page and from this script alike, so
// one visitor stays inside the public rate limits (predict 20/min, generate 4/min). Off by default; assertions unchanged.
const GAP = process.env.E2E_PACE ? { predict: 3200, generate: 16000 } : { predict: 0, generate: 0 };
const lastCall = { predict: 0, generate: 0 };
let paceChain = Promise.resolve();
const pace = (url) => {
  const kind = /\/api\/predict$/.test(url) ? 'predict' : /\/api\/generate$/.test(url) ? 'generate' : null;
  if (!kind || !GAP[kind]) return Promise.resolve();
  paceChain = paceChain.then(async () => {
    const wait = lastCall[kind] + GAP[kind] - Date.now();
    if (wait > 0) await new Promise((r) => setTimeout(r, wait));
    lastCall[kind] = Date.now();
  });
  return paceChain;
};
const results = [];
const check = (name, ok, detail = '') => {
  results.push({ name, ok: !!ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};
// Same formatting as src/lib/format.ts
const pct = (x) => `${(100 * x).toFixed(1)}%`;
const tok = (s) => { const t = s.replace(/\n/g, '⏎').trim(); return t === '' ? '␣' : t; };
const pp = (d) => { const a = Math.abs(100 * d); const v = a < 0.095 ? a.toFixed(2) : a.toFixed(1); return Number(v) === 0 ? '0.0' : `${d > 0 ? '+' : '−'}${v}`; };
const small = (x) => {
  if (x === 0) return '0';
  if (Math.abs(x) >= 0.001) return String(Number(x.toPrecision(3)));
  const [m, e] = x.toExponential(1).split('e');
  const sup = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  return `${m}×10${e.replace('+', '').split('').map((c) => sup[c] ?? c).join('')}`;
};
const pct0 = (x) => `${(100 * x).toFixed(0)}%`;
const gen = async (model, text, max_new, decoding) => {
  await pace(`${BASE}/api/generate`);
  const r = await fetch(`${BASE}/api/generate`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model, text, max_new, decoding }) });
  const blocks = (await r.text()).trim().split('\n\n');
  const last = blocks.at(-1);
  return { status: r.status, done: /^event: done/.test(last) ? JSON.parse(last.split('\ndata: ')[1]) : null };
};
const REC_GEN = load('generation_recordings.json');
const PRESETS = (await (await fetch(`${BASE}/api/health`)).json()).generation.presets;
const dec = (name, seed = 0) => { const { label, ...d } = PRESETS[name]; return { ...d, seed: d.method === 'sample' ? seed : 0 }; };
const api = async (model, text) => {
  await pace(`${BASE}/api/predict`);
  const r = await fetch(`${BASE}/api/predict`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model, text }) });
  return { status: r.status, body: await r.json() };
};

const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ['--no-sandbox'] });
try {
  const page = await browser.newPage();
  const errors = [];
  const failed = [];
  let blocked = 0;                                   // requests aborted on purpose (recorded-fallback check)
  page.on('console', (m) => m.type() === 'error' && !/422/.test(m.text()) && !(blocked > 0 && /net::ERR_FAILED/.test(m.text()) && blocked--) && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('requestfailed', (r) => failed.push(r.url()));
  page.on('response', (r) => r.status() >= 400 && !(r.status() === 422 && /\/api\/(predict|generate)$/.test(r.url())) && failed.push(`${r.status()} ${r.url()}`));
  let blockGenerate = false;
  await page.setRequestInterception(true);
  page.on('request', (req) => (blockGenerate && req.url().endsWith('/api/generate') ? (blocked++, req.abort()) : pace(req.url()).then(() => req.continue())));

  const settled = async () => {
    await page.waitForFunction(() => {
      const res = document.querySelector('[data-testid=results]');
      const s = document.querySelector('[data-testid=status]')?.textContent ?? '';
      return res && !res.classList.contains('opacity-50') && / ms$/.test(s);
    }, { timeout: 30000 });
  };
  const shown = () => page.evaluate(() => {
    const txt = (sel) => document.querySelector(sel)?.textContent ?? null;
    const out = { status: txt('[data-testid=status]'), original: txt('[data-testid=original]'), panels: {}, cells: {} };
    for (const a of ['relu', 'topk', 'jumprelu']) {
      const p = document.querySelector(`[data-testid=panel-${a}]`);
      out.panels[a] = p ? { text: p.textContent, top: p.querySelector('[data-testid=top-token]')?.textContent ?? null,
        unavailable: !!p.querySelector('[data-testid=unavailable]') } : null;
      for (const row of ['same', 'conf', 'kl', 'cos', 'err', 'l0', 'heldout']) out.cells[`${row}-${a}`] = txt(`[data-testid=cell-${row}-${a}]`);
    }
    return out;
  });
  const matches = (v, r) => {
    let ok = v.status.startsWith(`${r.n_tokens} token`) && v.original.includes(tok(r.original_top.token)) && v.original.includes(pct(r.original_top.p));
    for (const s of r.saes) {
      const P = v.panels[s.arch];
      if (!s.available) { ok = ok && P.unavailable && ['same', 'conf', 'kl', 'cos', 'err', 'l0'].every((k) => v.cells[`${k}-${s.arch}`] === '—'); continue; }
      const m = s.metrics;
      ok = ok && !P.unavailable && P.top === tok(s.top[0].token) && s.top.every((t) => P.text.includes(tok(t.token)) && P.text.includes(pct(t.p)))
        && v.cells[`same-${s.arch}`] === (m.same_top_token ? 'Yes' : 'No') && v.cells[`conf-${s.arch}`] === `${pp(m.confidence_change)} pp`
        && v.cells[`kl-${s.arch}`] === small(m.kl) && v.cells[`cos-${s.arch}`] === m.cosine.toFixed(3)
        && v.cells[`err-${s.arch}`] === small(m.normalized_error) && v.cells[`l0-${s.arch}`] === m.l0.toFixed(1);
    }
    return ok;
  };
  const typeAndEnter = async (text) => {
    await page.$eval('[data-testid=input]', (el) => { el.focus(); el.select(); });
    await page.keyboard.press('Backspace');
    const lines = text.split('\n');
    for (const [i, line] of lines.entries()) {
      await page.keyboard.type(line);
      if (i < lines.length - 1) { await page.keyboard.down('Shift'); await page.keyboard.press('Enter'); await page.keyboard.up('Shift'); }
    }
    await page.keyboard.press('Enter');
  };

  await page.setViewport({ width: 1440, height: 900 });
  const t0 = Date.now();
  await page.goto(BASE, { waitUntil: 'load' });
  check('page loads', Date.now() - t0 < 5000, `${Date.now() - t0} ms`);
  await settled();
  check('first prediction appears without user action', true, `${Date.now() - t0} ms after navigation`);

  const tabs = await page.$$eval('[role=tab]', (ts) => ts.map((t) => t.textContent));
  check('exactly two model tabs', tabs.join('|') === 'GPT-2 Small|Gemma-2-2B', tabs.join(' | '));
  const ctrl = await page.evaluate(() => ({
    buttons: [...document.querySelectorAll('button')].map((b) => b.dataset.testid ?? b.getAttribute('role')),
    other: document.querySelectorAll('select, input, a[href]').length,
    textareas: document.querySelectorAll('textarea').length,
  }));
  check('controls: tabs, one input, mode toggle, Predict, suggestions only',
    ctrl.other === 0 && ctrl.textareas === 1 && ctrl.buttons.every((b) => ['tab', 'predict', 'suggestion', 'radio'].includes(b))
    && ctrl.buttons.filter((b) => b === 'radio').length === 2, ctrl.buttons.join(','));
  const body = await page.$eval('body', (b) => b.innerText);
  check('no LIVE badges, recordings or technical selectors', !/\bLIVE\b|recording|checkpoint|\bseed\b|methodology/i.test(body));

  // Suggested prompt (auto-run on load): TopK panel and original top token equal the verified recording
  {
    const v = await shown();
    const e = REC.gpt2.examples.find((x) => x.prompt === 'The cat sat on the');
    const ok = v.panels.topk.top === tok(e.with_sae[0].token) && e.with_sae.every((t) => v.panels.topk.text.includes(pct(t.p)))
      && v.original.includes(tok(e.without_sae[0].token)) && v.original.includes(pct(e.without_sae[0].p));
    check('GPT-2 TopK panel equals the verified recording', ok, `${v.panels.topk.top}; ${v.original}`);
    const h = await (await fetch(`${BASE}/api/health`)).json();
    const held = h.models.gpt2.saes.every((s) => v.cells[`heldout-${s.arch}`] === pct(s.heldout.top1_agreement));
    check('three GPT-2 panels and held-out row shown', ['relu', 'topk', 'jumprelu'].every((a) => v.panels[a] && !v.panels[a].unavailable) && held,
      ['relu', 'topk', 'jumprelu'].map((a) => v.cells[`heldout-${a}`]).join(' / '));
    check('no Without-SAE panel', !(await page.$('[data-testid=panel-without]')) && !/Without SAE/.test(await page.$eval('body', (b) => b.innerText)));
  }

  const CUSTOM = ['My favourite food is', 'def add(a, b):\n    return', 'Die Hauptstadt von Italien ist', 'After the long winter, the farmers finally'];
  for (const model of ['gpt2', 'gemma']) {
    if (model === 'gemma') {
      await (await page.$$('[role=tab]'))[1].click();
      await settled();
      const v = await shown();
      const last = await page.$eval('[data-testid=input]', (el) => el.value);   // last submitted prompt (a suggestion)
      const r = (await api('gemma', last)).body;
      check('tab switch reruns the last prompt on Gemma', matches(v, r), v.panels.jumprelu.top);
      check('Gemma: ReLU and TopK shown as not available, JumpReLU live',
        v.panels.relu.unavailable && v.panels.topk.unavailable && !v.panels.jumprelu.unavailable
        && !r.saes[0].available && !r.saes[1].available && r.saes[2].available);
    }
    let n = 0;
    for (const text of CUSTOM) {
      await typeAndEnter(text);
      await settled();
      const v = await shown();
      const a = await api(model, text);
      const b = await api(model, text);
      const ok = a.status === 200 && matches(v, a.body) && JSON.stringify({ ...a.body, elapsed_ms: 0 }) === JSON.stringify({ ...b.body, elapsed_ms: 0 });
      if (ok) n += 1; else console.log('   mismatch:', model, JSON.stringify(text), JSON.stringify(v));
    }
    check(`${model}: typed prompts show exactly the live API result (and repeat identically)`, n === CUSTOM.length, `${n}/${CUSTOM.length}`);
    // suggestion click
    await (await page.$$('[data-testid=suggestion]'))[1].click();
    await settled();
    const sug = await page.$eval('[data-testid=input]', (el) => el.value);
    check(`${model}: suggestion fills the input and runs`, matches(await shown(), (await api(model, sug)).body), sug);
    await page.screenshot({ path: `${OUT}/desktop_${model}.png`, fullPage: true });
  }

  // ------------------------------------------------------------------------------------------ paragraph mode
  const radio = (group, label) => page.evaluate((g, l) => [...document.querySelectorAll(`[data-testid=${g}] [role=radio]`)].find((b) => b.textContent === l).click(), group, label);
  const genShown = () => page.evaluate(() => {
    const t = (sel) => document.querySelector(sel)?.textContent ?? null;
    const out = { status: t('[data-testid=status]'), btn: t('[data-testid=predict]'), ref: t('[data-testid=reference-text]'), recorded: !!document.querySelector('[data-testid=recorded]'), note: t('[data-testid=decoding-note]'), cards: {}, cells: {} };
    for (const a of ['relu', 'topk', 'jumprelu']) {
      const c = document.querySelector(`[data-testid=gen-panel-${a}]`);
      out.cards[a] = c ? { text: c.querySelector('[data-testid=gen-text]')?.textContent ?? null, unavailable: !!c.querySelector('[data-testid=unavailable]') } : null;
      for (const row of ['prefix', 'rep', 'kl', 'top1', 'nll', 'cos', 'err', 'l0']) out.cells[`${row}-${a}`] = t(`[data-testid=seq-cell-${row}-${a}]`);
    }
    return out;
  });
  const genDone = async (timeout = 60000) => page.waitForFunction(() => document.querySelector('[data-testid=predict]')?.textContent === 'Generate'
    && document.querySelector('[data-testid=gen-results]') && !/…/.test(document.querySelector('[data-testid=seq-comparison]')?.textContent ?? '…'), { timeout });
  const genMatches = (v, d, prompt) => {
    const P = prompt.trimEnd();
    let ok = v.ref === P + d.streams.original.text;
    for (const a of ['relu', 'topk', 'jumprelu']) {
      const s = d.streams[a], t = d.teacher_forced[a], c = v.cards[a];
      if (!s) { ok = ok && c.unavailable && ['prefix', 'kl', 'top1'].every((k) => v.cells[`${k}-${a}`] === '—'); continue; }
      ok = ok && !c.unavailable && c.text === P + s.text
        && v.cells[`prefix-${a}`] === `${s.identical_prefix} / ${s.n_generated}`
        && v.cells[`rep-${a}`] === (s.repeated_4gram_rate == null ? '—' : pct0(s.repeated_4gram_rate))
        && v.cells[`kl-${a}`] === small(t.kl) && v.cells[`top1-${a}`] === pct(t.top1_agreement)
        && v.cells[`nll-${a}`] === (t.nll_increase < 0 ? `−${small(-t.nll_increase)}` : small(t.nll_increase))
        && v.cells[`cos-${a}`] === t.cosine.toFixed(3) && v.cells[`err-${a}`] === small(t.normalized_error) && v.cells[`l0-${a}`] === t.l0.toFixed(1);
    }
    return ok;
  };
  await (await page.$$('[role=tab]'))[0].click();
  await settled();
  await radio('mode', 'Full paragraph');
  const lens = await page.$$eval('[data-testid=length] [role=radio]', (bs) => bs.map((b) => b.textContent));
  check('paragraph toggle: lengths 64/128/256 and Generate', lens.join(',') === '64,128,256' && (await genShown()).btn === 'Generate', lens.join(','));
  {
    await radio('length', '128');
    await typeAndEnter('The cat sat on the');
    const lengths = [];
    for (let i = 0; i < 40 && lengths.length < 4; i += 1) {
      const v = await genShown();
      if (v.btn === 'Stop' && v.ref) lengths.push(v.ref.length);
      await new Promise((r) => setTimeout(r, 400));
    }
    check('GPT-2: text streams in while generating (Stop shown)', lengths.length >= 3 && lengths.at(-1) > lengths[0], lengths.join(' → '));
    await genDone();
    const v = await genShown();
    const sel = await page.$$eval('[data-testid=decoding] [role=radio]', (bs) => bs.map((b) => `${b.textContent}${b.getAttribute('aria-checked') === 'true' ? '*' : ''}`));
    check('decoding selector: Greedy / Sampled, the study default (Sampled) selected', sel.join(',') === 'Greedy,Sampled*', `${sel.join(',')}; preset ${PRESETS.sample.label}`);
    const d = (await gen('gpt2', 'The cat sat on the', 128, dec('sample', 0))).done;
    check('GPT-2 sampled (seed 0): reference, three cards and all metric cells equal a direct /api/generate call (reproducible)', genMatches(v, d, 'The cat sat on the'), v.status);
    check('GPT-2: context limit reported (prompt + generated <= 127)', d.context_cut && d.n_prompt + d.budget === 127 && /context limit/.test(v.status), v.status);
    await page.screenshot({ path: `${OUT}/desktop_paragraph_gpt2.png`, fullPage: true });
    await page.click('[data-testid=seed]');
    await page.waitForFunction(() => document.querySelector('[data-testid=seed]')?.textContent.includes('Seed 1'));
    await page.waitForFunction(() => document.querySelector('[data-testid=predict]')?.textContent === 'Stop', { timeout: 10000 });
    await genDone();
    const v1 = await genShown();
    const d1 = (await gen('gpt2', 'The cat sat on the', 128, dec('sample', 1))).done;
    check('new seed: resampled with seed 1, equal to a direct call, different text from seed 0',
      genMatches(v1, d1, 'The cat sat on the') && d1.streams.original.text !== d.streams.original.text, v1.note);
    await radio('decoding', 'Greedy');
    await page.click('[data-testid=predict]');
    await page.waitForFunction(() => document.querySelector('[data-testid=predict]')?.textContent === 'Stop', { timeout: 10000 });
    await genDone();
    const vg = await genShown();
    const dg = (await gen('gpt2', 'The cat sat on the', 128, dec('greedy'))).done;
    check('Greedy: equal to a direct greedy call; seed control hidden; note says greedy',
      genMatches(vg, dg, 'The cat sat on the') && !(await page.$('[data-testid=seed]')) && /Decoding: greedy/.test(vg.note), vg.note);
    await radio('decoding', 'Sampled');
  }
  {
    await (await page.$$('[role=tab]'))[1].click();
    await radio('length', '256');
    const text = 'After the long winter, the farmers finally';
    await typeAndEnter(text);
    await genDone(90000);
    const v = await genShown();
    const d = (await gen('gemma', text, 256, dec('sample', 1))).done;          // the seed chosen above persists
    check('Gemma paragraph (256): reference, JumpReLU card and metrics equal a direct /api/generate call; ReLU/TopK unavailable',
      genMatches(v, d, text) && v.cards.relu.unavailable && v.cards.topk.unavailable, `${d.streams.original.n_generated}/${d.streams.jumprelu.n_generated} tokens`);
    await page.screenshot({ path: `${OUT}/desktop_paragraph_gemma.png`, fullPage: true });
    await typeAndEnter('Once upon a time');
    await page.waitForFunction(() => document.querySelector('[data-testid=predict]')?.textContent === 'Stop', { timeout: 10000 });
    await new Promise((r) => setTimeout(r, 1200));
    await page.click('[data-testid=predict]');
    await page.waitForFunction(() => /Stopped after/.test(document.querySelector('[data-testid=status]')?.textContent ?? ''), { timeout: 10000 });
    check('Stop ends a running generation', (await genShown()).btn === 'Generate', (await genShown()).status);
  }
  {
    await (await page.$$('[role=tab]'))[0].click();
    await radio('length', '64');
    blockGenerate = true;
    await typeAndEnter('The cat sat on the');
    await page.waitForSelector('[data-testid=recorded]', { timeout: 15000 });
    blockGenerate = false;
    const v = await genShown();
    const e = REC_GEN.entries.find((x) => x.model === 'gpt2' && x.text === 'The cat sat on the' && x.max_new === 64).result;
    check('live failure: labelled recorded output equal to the recording', v.recorded && genMatches(v, e, 'The cat sat on the') && /Recorded output \(not live, greedy\)/.test(v.status), v.status);
    failed.splice(0, failed.length, ...failed.filter((u) => !u.endsWith('/api/generate')));       // the blocked request
    await page.setViewport({ width: 390, height: 844 });
    await new Promise((r) => setTimeout(r, 150));
    check('paragraph mode: no horizontal overflow at 390 px', !(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)));
    await page.screenshot({ path: `${OUT}/mobile_paragraph.png`, fullPage: false });
    await page.setViewport({ width: 1440, height: 900 });
    await typeAndEnter('a' + ' a'.repeat(126));
    await page.waitForSelector('[data-testid=error]', { timeout: 15000 });
    check('paragraph: prompt with no room left refused with a message', /context/.test(await page.$eval('[data-testid=error]', (n) => n.textContent)));
    await radio('mode', 'Next token');
  }

  // Errors
  await (await page.$$('[role=tab]'))[0].click();
  await settled();
  await typeAndEnter('word '.repeat(300).trim());
  await page.waitForSelector('[data-testid=error]', { timeout: 15000 });
  const err = await page.$eval('[data-testid=error]', (n) => n.textContent);
  check('over-limit prompt refused with a clear message', /at most 127/.test(err), err);
  check('no stale result shown after an error', (await page.$('[data-testid=results]')) === null);
  await page.screenshot({ path: `${OUT}/error_gpt2.png` });

  await page.setViewport({ width: 1280, height: 800 });
  check('no horizontal overflow at 1280 px', !(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)));
  await typeAndEnter('The cat sat on the');
  await settled();
  await page.setViewport({ width: 390, height: 844 });
  await new Promise((r) => setTimeout(r, 150));
  check('no horizontal overflow at 390 px', !(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)));
  await page.screenshot({ path: `${OUT}/mobile_gpt2.png`, fullPage: true });

  check('no console errors', errors.length === 0, errors.join(' | '));
  check('no unexpected failed requests', failed.length === 0, failed.join(' | '));
} finally {
  await browser.close();
}
fs.writeFileSync(`${OUT}/e2e_results.json`, JSON.stringify({ base: BASE, date: new Date().toISOString(), results }, null, 1));
const nOk = results.filter((r) => r.ok).length;
console.log(`\n${nOk}/${results.length} checks passed`);
process.exit(nOk === results.length ? 0 : 1);
