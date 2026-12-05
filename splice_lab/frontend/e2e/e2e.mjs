// End-to-end browser test (Phase 6). Uses the system Chrome through puppeteer-core.
//   node e2e/e2e.mjs [baseUrl] [outDir]
// Checks: all six sections render; no console errors; the live splice result shown on the page equals the API response;
// selectors reach real checkpoints; recorded fallback works; desktop and laptop screenshots.
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:5173';
const OUT = process.argv[3] ?? '../screenshots';
fs.mkdirSync(OUT, { recursive: true });
const CHROME = process.env.CHROME ?? '/usr/bin/google-chrome';
const results = [];
const check = (name, ok, detail = '') => {
  results.push({ name, ok: !!ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};
const fmt4 = (x) => x.toFixed(4);

const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ['--no-sandbox'] });
try {
  const page = await browser.newPage();
  const consoleErrors = [];
  page.on('console', (m) => m.type() === 'error' && consoleErrors.push(m.text()));
  page.on('pageerror', (e) => consoleErrors.push(String(e)));
  const responses = [];
  page.on('response', async (r) => {
    if (r.url().endsWith('/v1/next-token') && r.request().method() === 'POST') {
      try {
        responses.push({ status: r.status(), body: await r.json(), req: JSON.parse(r.request().postData()) });
      } catch {
        /* aborted */
      }
    }
  });

  await page.setViewport({ width: 1440, height: 900 });
  await page.goto(BASE, { waitUntil: 'networkidle0' });
  for (const id of ['question', 'lab', 'properties', 'methods', 'gemma', 'conclusions']) check(`section #${id} rendered`, await page.$(`#${id}`));
  const mode = await page.$eval('header', (h) => h.textContent);
  const live = /Live/.test(mode);
  check('status chip shown', /Live|Recorded|Offline|Connecting/.test(mode), mode.trim().slice(-40));

  if (live) {
    await page.waitForFunction(() => document.querySelector('#lab')?.textContent?.includes('Verdict for this prompt'), { timeout: 30000 });
    const r = responses.at(-1);
    check('live request answered 200', r?.status === 200, r?.req?.sae_id);
    const text = await page.$eval('#lab', (e) => e.textContent);
    check('page shows API KL (whole prompt)', text.includes(fmt4(r.body.prompt.sae.kl_mean)), fmt4(r.body.prompt.sae.kl_mean));
    check('page shows API ΔCE (whole prompt)', text.includes(fmt4(r.body.prompt.sae.delta_ce)), fmt4(r.body.prompt.sae.delta_ce));
    check('page shows API argmax token', text.includes(r.body.final.argmax_token.original.trim()), r.body.final.argmax_token.original);
    check('identity control exactly zero', r.body.controls.identity_max_abs_logprob_diff === 0);
    await page.screenshot({ path: `${OUT}/desktop_full_live.png`, fullPage: true });

    // every layer button maps to a real checkpoint and returns a result
    for (const L of ['L1', 'L3', 'L11']) {
      const n = responses.length;
      const [btn] = await page.$$(`xpath/.//section[@id='lab']//button[normalize-space()='${L}']`);
      await btn.click();
      await page.waitForFunction((k) => window.__n === undefined || true, {}, n);
      await page.waitForResponse((x) => x.url().endsWith('/v1/next-token'), { timeout: 30000 });
      await new Promise((res) => setTimeout(res, 400));
      const last = responses.at(-1);
      check(`layer ${L} → live checkpoint`, last?.status === 200 && last.body.layer === Number(L.slice(1)), last?.body?.sae_id);
    }
    // bad input: too long a prompt gives a clear error, not a crash (its HTTP 400 is the expected console entry)
    const errorsBefore = consoleErrors.length;
    await page.$eval('#prompt', (el) => {
      const set = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set;
      set.call(el, 'word '.repeat(200));
      el.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await page.click('#lab form button[type=submit]');
    await page.waitForResponse((x) => x.url().endsWith('/v1/next-token'), { timeout: 30000 });
    await new Promise((res) => setTimeout(res, 300));
    const errText = await page.$eval('#lab', (e) => e.textContent);
    check('over-long prompt rejected with message', /cannot be spliced/.test(errText) && /127 tokens/.test(errText));
    const added = consoleErrors.splice(errorsBefore);
    check('exactly one 400 logged for the bad input', added.length === 1 && /status of 400/.test(added[0]), added.join(' | '));
    await page.click('xpath/.//section[@id="lab"]//button[normalize-space()="Reset"]');
    await page.waitForResponse((x) => x.url().endsWith('/v1/next-token'), { timeout: 30000 });

    // methods: live A/B
    await page.click('xpath/.//section[@id="methods"]//button[normalize-space()="Compare"]');
    await page.waitForFunction(() => (document.querySelector('#methods')?.textContent?.match(/KL \d/g) ?? []).length >= 2, { timeout: 60000 });
    check('methods live comparison renders both SAEs', true);
    await (await page.$('#methods')).screenshot({ path: `${OUT}/desktop_methods.png` });
  }

  // recorded fallback (forced from the header toggle)
  const toggle = await page.$('xpath/.//header//button[contains(., "use recordings")]');
  if (toggle) {
    await toggle.click();
    await page.waitForFunction(() => document.querySelector('header')?.textContent?.includes('Recorded'), { timeout: 10000 });
    await page.waitForFunction(() => document.querySelector('#lab')?.textContent?.includes('Verdict for this prompt'), { timeout: 30000 });
    const t = await page.$eval('#lab', (e) => e.textContent);
    check('recorded fallback renders a result', t.includes('Recorded'));
    await page.screenshot({ path: `${OUT}/desktop_recorded.png`, fullPage: false, clip: { x: 0, y: (await page.$eval('#lab', (e) => e.getBoundingClientRect().top + window.scrollY)), width: 1440, height: 1600 } });
    const back = await page.$('xpath/.//header//button[contains(., "use live")]');
    if (back) await back.click();
  } else check('recorded fallback toggle available', false, 'no fallback index');

  // laptop layout
  await page.setViewport({ width: 1280, height: 800 });
  await page.goto(BASE, { waitUntil: 'networkidle0' });
  await new Promise((res) => setTimeout(res, 1500));
  await page.screenshot({ path: `${OUT}/laptop_top.png` });
  for (const id of ['properties', 'gemma', 'conclusions']) await (await page.$(`#${id}`)).screenshot({ path: `${OUT}/laptop_${id}.png` });
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
  check('no horizontal overflow at 1280 px', !overflow);

  check('no console errors', consoleErrors.length === 0, consoleErrors.slice(0, 3).join(' | '));
} finally {
  await browser.close();
}
fs.writeFileSync(`${OUT}/e2e_results.json`, JSON.stringify({ base: BASE, when: new Date().toISOString(), results }, null, 1));
const failed = results.filter((r) => !r.ok).length;
console.log(`\n${results.length - failed}/${results.length} checks passed`);
process.exit(failed ? 1 : 0);
