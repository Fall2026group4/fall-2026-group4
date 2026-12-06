// End-to-end browser test of the live playground (system Chrome through puppeteer-core), against the running API.
//   node e2e/e2e.mjs [baseUrl] [outDir]
// Checks: only the intended controls; typed prompts (Enter) and suggestions run live inference; every displayed token,
// probability and metric equals a direct /api/predict call for the same text; a suggested prompt equals the verified
// recording; tab switch reruns on the other model; repeated calls identical; input errors shown inline; no console
// errors or unexpected failed requests; no horizontal overflow at 1280 and 390 px. Writes screenshots to outDir.
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:5173';
const OUT = process.argv[3] ?? '../screenshots';
fs.mkdirSync(OUT, { recursive: true });
const load = (f) => JSON.parse(fs.readFileSync(new URL(`../../data/${f}`, import.meta.url)));
const REC = { gpt2: load('demo_gpt2.json'), gemma: load('demo_gemma.json') };
const CHROME = process.env.CHROME ?? '/usr/bin/google-chrome';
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
const api = async (model, text) => {
  const r = await fetch(`${BASE}/api/predict`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model, text }) });
  return { status: r.status, body: await r.json() };
};

const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ['--no-sandbox'] });
try {
  const page = await browser.newPage();
  const errors = [];
  const failed = [];
  page.on('console', (m) => m.type() === 'error' && !/422/.test(m.text()) && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('requestfailed', (r) => failed.push(r.url()));
  page.on('response', (r) => r.status() >= 400 && !(r.status() === 422 && r.url().endsWith('/api/predict')) && failed.push(`${r.status()} ${r.url()}`));

  const settled = async () => {
    await page.waitForFunction(() => {
      const res = document.querySelector('[data-testid=results]');
      const s = document.querySelector('[data-testid=status]')?.textContent ?? '';
      return res && !res.classList.contains('opacity-50') && / ms$/.test(s);
    }, { timeout: 30000 });
  };
  const shown = () => page.evaluate(() => ({
    tops: [...document.querySelectorAll('[data-testid=top-token]')].map((n) => n.textContent),
    w: document.querySelector('[data-testid=panel-without]').textContent,
    s: document.querySelector('[data-testid=panel-with]').textContent,
    rows: [...document.querySelectorAll('[data-testid=shift-row]')].map((r) => r.textContent),
    metrics: Object.fromEntries([...document.querySelectorAll('[data-testid^=metric-]:not([data-testid=metric-value])')].map((m) => [m.dataset.testid.slice(7), m.querySelector('[data-testid=metric-value]').textContent])),
    status: document.querySelector('[data-testid=status]').textContent,
  }));
  const matches = (v, r) => {
    const m = r.metrics;
    return v.tops[0] === tok(r.without_sae[0].token) && v.tops[1] === tok(r.with_sae[0].token)
      && r.without_sae.every((t) => v.w.includes(tok(t.token)) && v.w.includes(pct(t.p)))
      && r.with_sae.every((t) => v.s.includes(tok(t.token)) && v.s.includes(pct(t.p)))
      && v.rows.length === r.union.length && r.union.every((t, j) => v.rows[j].startsWith(tok(t.token)) && v.rows[j].endsWith(pp(t.p_with - t.p_without)))
      && v.metrics.same === (m.same_top_token ? 'Preserved' : 'Changed') && v.metrics.conf === `${pp(m.confidence_change)} pp`
      && v.metrics.kl === small(m.kl) && v.metrics.cos === m.cosine.toFixed(3) && v.metrics.err === small(m.relative_error)
      && v.status.startsWith(`${r.n_tokens} token`);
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
  check('controls: tabs, one input, Predict, suggestions only',
    ctrl.other === 0 && ctrl.textareas === 1 && ctrl.buttons.every((b) => ['tab', 'predict', 'suggestion'].includes(b)), ctrl.buttons.join(','));
  const body = await page.$eval('body', (b) => b.innerText);
  check('no LIVE badges, recordings or technical selectors', !/\bLIVE\b|recording|checkpoint|\bseed\b|methodology/i.test(body));

  // Suggested prompt (auto-run on load) equals the verified recording (GPT-2: same code and precision)
  {
    const v = await shown();
    const e = REC.gpt2.examples.find((x) => x.prompt === 'The cat sat on the');
    const ok = v.tops[0] === tok(e.without_sae[0].token) && v.tops[1] === tok(e.with_sae[0].token)
      && e.without_sae.every((t) => v.w.includes(pct(t.p))) && e.with_sae.every((t) => v.s.includes(pct(t.p)));
    check('GPT-2 suggested prompt equals the verified recording', ok, v.tops.join(' / '));
  }

  const CUSTOM = ['My favourite food is', 'def add(a, b):\n    return', 'Die Hauptstadt von Italien ist', 'After the long winter, the farmers finally'];
  for (const model of ['gpt2', 'gemma']) {
    if (model === 'gemma') {
      await (await page.$$('[role=tab]'))[1].click();
      await settled();
      const v = await shown();
      const last = await page.$eval('[data-testid=input]', (el) => el.value);   // last submitted prompt (a suggestion)
      const r = (await api('gemma', last)).body;
      check('tab switch reruns the last prompt on Gemma', matches(v, r), v.tops.join(' / '));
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

  // Errors
  await (await page.$$('[role=tab]'))[0].click();
  await settled();
  await typeAndEnter('word '.repeat(300).trim());
  await page.waitForSelector('[data-testid=error]', { timeout: 15000 });
  const err = await page.$eval('[data-testid=error]', (n) => n.textContent);
  check('over-limit prompt refused with a clear message', /at most 127/.test(err), err);
  check('no stale result shown after an error', (await page.$('[data-testid=results]')) === null);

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
