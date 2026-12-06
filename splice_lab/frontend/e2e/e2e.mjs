// End-to-end browser test of the two-model demo (system Chrome through puppeteer-core).
//   node e2e/e2e.mjs [baseUrl] [outDir]
// Checks: two tabs only; for every model and every prompt the page shows exactly the tokens and probabilities in
// data/demo_{gpt2,gemma}.json; no live-inference or technical controls; no console errors or failed requests; no
// horizontal overflow at 1280 and 390 px; load timing. Writes screenshots to outDir.
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:5173';
const OUT = process.argv[3] ?? '../screenshots';
fs.mkdirSync(OUT, { recursive: true });
const load = (f) => JSON.parse(fs.readFileSync(new URL(`../../data/${f}`, import.meta.url)));
const MODELS = [['GPT-2 Small', load('demo_gpt2.json'), 'gpt2'], ['Gemma-2-2B', load('demo_gemma.json'), 'gemma']];
const CHROME = process.env.CHROME ?? '/usr/bin/google-chrome';
const results = [];
const check = (name, ok, detail = '') => {
  results.push({ name, ok: !!ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};
const pct = (x) => `${(100 * x).toFixed(1)}%`;
const tok = (s) => { const t = s.replace(/\n/g, '⏎').trim(); return t === '' ? '␣' : t; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ['--no-sandbox'] });
try {
  const page = await browser.newPage();
  const errors = [];
  const failed = [];
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('requestfailed', (r) => failed.push(r.url()));
  page.on('response', (r) => r.status() >= 400 && failed.push(`${r.status()} ${r.url()}`));

  await page.setViewport({ width: 1440, height: 900 });
  const t0 = Date.now();
  await page.goto(BASE, { waitUntil: 'load' });
  const tLoad = Date.now() - t0;
  const fcp = await page.evaluate(() => performance.getEntriesByName('first-contentful-paint')[0]?.startTime ?? null);
  check('page loads', tLoad < 5000, `load ${tLoad} ms, first contentful paint ${fcp ? Math.round(fcp) : '?'} ms`);

  const tabs = await page.$$eval('[role=tab]', (ts) => ts.map((t) => t.textContent));
  check('exactly two model tabs', tabs.join('|') === 'GPT-2 Small|Gemma-2-2B', tabs.join(' | '));
  const buttons = await page.$$eval('button', (bs) => bs.length);
  check('only tabs and prompts are controls', (await page.$$('select, input, textarea, a[href]')).length === 0 && buttons === 2 + 16, `${buttons} buttons`);
  const body = await page.$eval('body', (b) => b.innerText);
  check('no live-inference or technical controls', !/\bLIVE\b|recording|backend|seed|checkpoint|methodology/i.test(body));

  for (const [mi, [label, d, key]] of MODELS.entries()) {
    await (await page.$$('[role=tab]'))[mi].click();
    let mismatches = 0;
    for (const [i, e] of d.examples.entries()) {
      await (await page.$$('[data-testid=prompt]'))[i].click();
      const v = await page.evaluate(() => ({
        prompt: document.querySelector('[data-testid=prompt-text]').textContent,
        tops: [...document.querySelectorAll('[data-testid=top-token]')].map((n) => n.textContent),
        w: document.querySelector('[data-testid=panel-without]').textContent,
        s: document.querySelector('[data-testid=panel-with]').textContent,
        rows: [...document.querySelectorAll('[data-testid=shift-row]')].map((r) => r.textContent),
        pressed: [...document.querySelectorAll('[data-testid=prompt]')].findIndex((b) => b.getAttribute('aria-pressed') === 'true'),
      }));
      const ok = v.prompt.includes(e.prompt) && v.pressed === i
        && v.tops[0] === tok(e.without_sae[0].token) && v.tops[1] === tok(e.with_sae[0].token)
        && e.without_sae.every((t) => v.w.includes(tok(t.token)) && v.w.includes(pct(t.p)))
        && e.with_sae.every((t) => v.s.includes(tok(t.token)) && v.s.includes(pct(t.p)))
        && v.rows.length === e.union.length && e.union.every((t, j) => v.rows[j].startsWith(tok(t.token)));
      if (!ok) { mismatches += 1; console.log('   mismatch:', label, e.prompt, JSON.stringify(v.tops)); }
    }
    check(`${label}: every prompt shows exactly the verified data`, mismatches === 0, `${d.examples.length - mismatches}/${d.examples.length} prompts exact`);
    const summary = await page.$eval('[data-testid=summary]', (n) => n.textContent);
    check(`${label}: held-out agreement shown from data`, summary.includes(pct(d.reference.top1_agreement)) && summary.includes(d.reference.n_predictions.toLocaleString('en-US')), summary);

    const changed = d.examples.findIndex((e) => !e.same_top_token);
    await (await page.$$('[data-testid=prompt]'))[changed].click();
    await sleep(100);
    await page.screenshot({ path: `${OUT}/desktop_${key}.png` });
  }

  await page.setViewport({ width: 1280, height: 800 });
  check('no horizontal overflow at 1280 px', !(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)));
  await page.setViewport({ width: 390, height: 844 });
  await sleep(100);
  check('no horizontal overflow at 390 px', !(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)));
  await page.screenshot({ path: `${OUT}/mobile_gemma.png`, fullPage: true });

  check('no console errors', errors.length === 0, errors.join(' | '));
  check('no failed requests', failed.length === 0, failed.join(' | '));
} finally {
  await browser.close();
}
fs.writeFileSync(`${OUT}/e2e_results.json`, JSON.stringify({ base: BASE, date: new Date().toISOString(), results }, null, 1));
const nOk = results.filter((r) => r.ok).length;
console.log(`\n${nOk}/${results.length} checks passed`);
process.exit(nOk === results.length ? 0 : 1);
