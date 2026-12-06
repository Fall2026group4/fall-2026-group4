// End-to-end browser test of the static site (system Chrome through puppeteer-core).
//   node e2e/e2e.mjs [baseUrl] [outDir]
// Checks: the five sections render; the architecture diagram loads; every example on the page shows exactly the
// tokens and probabilities in data/examples.json; no live-inference controls remain; no console errors or failed
// requests; no horizontal overflow at laptop width; load timing. Writes screenshots to outDir.
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:5173';
const OUT = process.argv[3] ?? '../screenshots';
fs.mkdirSync(OUT, { recursive: true });
const ex = JSON.parse(fs.readFileSync(new URL('../../data/examples.json', import.meta.url)));
const CHROME = process.env.CHROME ?? '/usr/bin/google-chrome';
const results = [];
const check = (name, ok, detail = '') => {
  results.push({ name, ok: !!ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};
const pct = (x) => `${(100 * x).toFixed(1)}%`;
const tok = (s) => { const t = s.replace(/\n/g, '⏎').trim(); return t === '' ? '␣' : t; };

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

  for (const id of ['overview', 'architecture', 'next-token', 'results', 'limitations']) check(`section #${id} rendered`, await page.$(`#${id}`));
  const nav = await page.$$eval('header nav a', (as) => as.map((a) => a.textContent));
  check('navigation has five plain links', nav.length === 5 && nav.every((t) => !/^\d/.test(t)), nav.join(' | '));

  const img = await page.$eval('#architecture img', (i) => ({ ok: i.complete && i.naturalWidth > 0, w: i.getBoundingClientRect().width, src: i.src }));
  check('architecture diagram loads and is large', img.ok && img.w >= 1000, `${Math.round(img.w)} px wide`);

  const cards = await page.$$eval('[data-testid=example]', (cs) => cs.map((c) => ({ text: c.textContent, tops: [...c.querySelectorAll('[data-testid=top-token]')].map((n) => n.textContent) })));
  check('all examples shown', cards.length === ex.examples.length, `${cards.length}/${ex.examples.length}`);
  let mismatches = 0;
  for (const e of ex.examples) {
    const c = cards.find((x) => x.text.includes(e.prompt));
    const ok = c && c.tops[0] === tok(e.without_sae[0].token) && c.tops[1] === tok(e.with_sae[0].token)
      && [...e.without_sae, ...e.with_sae].every((t) => c.text.includes(pct(t.p)))
      && c.text.includes(e.same_top_token ? 'Same prediction' : 'Prediction changed');
    if (!ok) { mismatches += 1; console.log('   mismatch:', e.prompt); }
  }
  check('every displayed token and probability equals examples.json', mismatches === 0, `${ex.examples.length - mismatches}/${ex.examples.length} examples exact`);
  const nSame = ex.examples.filter((e) => e.same_top_token).length;
  check('both preserved and changed predictions are shown', nSame > 0 && nSame < ex.examples.length, `${nSame} preserved, ${ex.examples.length - nSame} changed`);

  const body = await page.$eval('body', (b) => b.innerText);
  check('no live-inference controls remain', !/use recordings|\bLIVE\b|Run splice|backend/i.test(body) && (await page.$$('select, input, textarea')).length === 0);
  check('research tables render', (await page.$$('#results table')).length === 3);

  await page.screenshot({ path: `${OUT}/desktop_full.png`, fullPage: true });
  for (const id of ['overview', 'architecture', 'next-token', 'results']) {
    await page.$eval(`#${id}`, (el) => el.scrollIntoView());
    await new Promise((r) => setTimeout(r, 150));
    await page.screenshot({ path: `${OUT}/desktop_${id}.png` });
  }

  await page.setViewport({ width: 1280, height: 800 });
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
  check('no horizontal overflow at 1280 px', !overflow);
  await page.setViewport({ width: 390, height: 844 });
  const overflowMobile = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
  check('no page-level horizontal overflow at 390 px', !overflowMobile);

  check('no console errors', errors.length === 0, errors.join(' | '));
  check('no failed requests', failed.length === 0, failed.join(' | '));
} finally {
  await browser.close();
}
fs.writeFileSync(`${OUT}/e2e_results.json`, JSON.stringify({ base: BASE, date: new Date().toISOString(), results }, null, 1));
const nOk = results.filter((r) => r.ok).length;
console.log(`\n${nOk}/${results.length} checks passed`);
process.exit(nOk === results.length ? 0 : 1);
