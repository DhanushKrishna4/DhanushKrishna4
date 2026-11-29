// Renders a page of this folder to PNG with the Chrome on this machine.
//   node render.mjs <page.html> <out.png> [--width 1000] [--height 400]
//                   [--dpr 2] [--transparent] [--selector #header]
// The page may expose `window.ready`, a promise to wait for (fonts, layout);
// whatever it resolves to is printed, so a page can report where things went.
import fs from 'node:fs';
import path from 'node:path';
import puppeteer from 'puppeteer-core';

const CHROME = process.env.CHROME_PATH || [
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
].find((p) => fs.existsSync(p));

export async function render(jobs) {
  const browser = await puppeteer.launch({
    executablePath: CHROME,
    headless: true,
    args: ['--allow-file-access-from-files', '--force-color-profile=srgb', '--font-render-hinting=none'],
  });
  try {
    for (const job of jobs) {
      const page = await browser.newPage();
      await page.setViewport({ width: job.width || 1000, height: job.height || 400, deviceScaleFactor: job.dpr || 2 });
      await page.goto('file://' + path.resolve(job.page) + (job.query || ''), { waitUntil: 'load' });
      const report = await page.evaluate(() => window.ready || null);
      const el = await page.$(job.selector || 'body');
      fs.mkdirSync(path.dirname(path.resolve(job.out)), { recursive: true });
      await el.screenshot({ path: job.out, omitBackground: !!job.transparent });
      console.log(path.basename(job.out), report ? JSON.stringify(report) : '');
      await page.close();
    }
  } finally {
    await browser.close();
  }
}

if (process.argv[1] === new URL(import.meta.url).pathname) {
  const a = process.argv.slice(2);
  const opt = (k, d) => { const i = a.indexOf(k); if (i < 0) return d; const v = a[i + 1]; a.splice(i, 2); return v; };
  const flag = (k) => { const i = a.indexOf(k); if (i < 0) return false; a.splice(i, 1); return true; };
  const width = +opt('--width', 1000), height = +opt('--height', 400), dpr = +opt('--dpr', 2);
  const selector = opt('--selector', undefined), transparent = flag('--transparent');
  const [page, out] = a;
  await render([{ page, out, width, height, dpr, selector, transparent }]);
}
