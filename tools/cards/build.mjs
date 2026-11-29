// Draws the eight project cards from the projects' own outputs (../exhibits)
// into ../../assets/<id>.png, 2000 x 760 (a 1000 x 380 design at 2x).
//   node tools/cards/build.mjs [id ...]
import fs from 'node:fs';
import path from 'node:path';
import puppeteer from 'puppeteer-core';
import sharp from 'sharp';

const here = path.dirname(new URL(import.meta.url).pathname);
const ex = (...p) => path.join(here, '..', 'exhibits', ...p);
const assets = path.join(here, '..', '..', 'assets');
const url = (p) => 'file://' + p;
const json = (p) => JSON.parse(fs.readFileSync(p, 'utf8'));
const CHROME = process.env.CHROME_PATH || ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/usr/bin/google-chrome'].find((p) => fs.existsSync(p));

function csv(p) {
  const [head, ...rows] = fs.readFileSync(p, 'utf8').trim().split('\n');
  const cols = head.split(',');
  return rows.map((r) => Object.fromEntries(r.split(',').map((v, i) => [cols[i], +v])));
}

// Orrery's `.stats on` readout, one operator per line, nested by its arrows.
function orreryPlan(text) {
  const lines = text.split('\n');
  const total = (text.match(/rows in ([\d.]+) ms/) || [])[1];
  const resultRows = +(text.match(/(\d+) rows in/) || [])[1];
  const ops = [];
  lines.forEach((line, i) => {
    const m = line.match(/^(\s*)(?:-> )?(\w+)\s+rows=(\d+) time=([\d.]+)ms \(([\d.]+)%\)\s+est=(\d+)/);
    if (!m) return;
    const depth = line.includes('->') ? (line.indexOf('->') / 2) + 1 : 0;
    const detail = (lines[i + 1] || '').trim();
    ops.push({ op: m[2], depth, rows: +m[3], ms: +m[4], pct: +m[5], est: +m[6], first: detail });
  });
  // Short labels for what each operator was doing in this query.
  for (const o of ops) {
    if (o.op === 'Scan') {
      const table = (o.first.match(/table=(\w+)/) || [])[1], pruned = +((o.first.match(/(\d+) column\(s\) pruned/) || [])[1] || 0);
      o.detail = table + (o.rows > 1000 && pruned ? `, ${pruned} of 9 columns pruned` : '');
    }
    else if (o.op === 'Filter') o.detail = o.first.replace(/^\(+|\)+$/g, '');
    else if (o.op === 'HashJoin') o.detail = 'on 2 keys';
    else if (o.op === 'NestedLoopJoin') { o.detail = 'boroughs × vendors'; o.highlight = true; }
    else if (o.op === 'HashAggregate') o.detail = 'by region';
    else if (o.op === 'Sort') o.detail = 'by trips';
    else o.detail = '';
  }
  const qerr = Math.max(...ops.map((o) => Math.max(o.rows, 1) / Math.max(o.est, 1)).map((q) => Math.max(q, 1 / q)));
  return { ops, total: `${(+total).toFixed(0)} ms`, result_rows: resultRows, maxQError: qerr,
    note: 'The optimizer joins the two small tables first, then makes one pass over the trips.' };
}

const data = {
  forge: () => {
    const d = json(ex('forge', 'spiral.json'));
    return { grid: d.grid, samples: d.samples, losses: d.losses };
  },
  meridian: () => json(ex('meridian', 'campaign.json')),
  mycelium: () => {
    const order = ['step-4', 'step-32', 'step-64', 'step-256', 'cut-256', 'step-268', 'step-316', 'step-512'];
    return {
      cells: '1,024',
      frames: order.map((n) => ({ src: url(ex('mycelium', 'frames', n + '.png')), step: +n.split('-')[1], cut: n.startsWith('cut') })),
    };
  },
  posterior: () => {
    const run = (name) => {
      const r = json(ex('posterior', name + '.json'));
      const y = r.diagnostics.parameters.find((p) => p.name === 'y');
      const pts = csv(ex('posterior', name + '.csv')).map((row) => [row['children[0]'], row.y]);
      return {
        points: pts.filter((_, i) => i % 2 === 0),
        ymin: Math.min(...pts.map((p) => p[1])),
        divergences: r.stats.divergences,
        rhat: y.rhat,
        ess: y.ess_bulk,
        ok: r.diagnostics.status === 'assessed',
        verdict: r.diagnostics.status === 'assessed' ? 'Diagnostics: no disagreement detected' : `Diagnostics: unreliable, ${r.diagnostics.message}`,
      };
    };
    return { centred: run('centred'), noncentred: run('noncentred') };
  },
  loom: () => json(ex('loom', 'loom.json')),
  escapement: () => {
    const d = json(ex('escapement', 'escapement.json'));
    d.leaderBefore = d.snapshots[0].nodes.find((n) => n.role === 'leader').id;
    return d;
  },
  orrery: () => orreryPlan(fs.readFileSync(ex('orrery', 'stats.txt'), 'utf8')),
  lucida: () => {
    const hero = fs.existsSync(ex('lucida', 'glass-16k-gpu.png')) ? 'glass-16k-gpu.png' : 'glass-hero-gpu.png';
    const log = fs.readFileSync(ex('lucida', 'render.log'), 'utf8');
    const rel = +log.match(/mean relative diff\s+([\d.e+-]+)/)[1];
    const floor = log.match(/difference is ([\d.]+)x the noise floor/)[1];
    const [m, e] = rel.toExponential(1).split('e');
    return {
      hero: url(ex('lucida', hero)), cpu: url(ex('lucida', 'glass-check-cpu.png')), gpu: url(ex('lucida', 'glass-check-gpu.png')),
      diff: url(ex('lucida', 'glass-check-diff40.png')), meanRel: `${m} × 10^${+e}`.replace('10^-4', '10⁻⁴'), floor, heroFile: hero,
    };
  },
};

const cards = json(path.join(here, 'cards.json'));
const only = process.argv.slice(2);
fs.mkdirSync(assets, { recursive: true });
const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ['--allow-file-access-from-files', '--force-color-profile=srgb', '--font-render-hinting=none'] });
try {
  for (const card of cards.filter((c) => !only.length || only.includes(c.id))) {
    const page = await browser.newPage();
    await page.setViewport({ width: 1000, height: 380, deviceScaleFactor: 2 });
    await page.goto(url(path.join(here, 'card.html')), { waitUntil: 'load' });
    const d = data[card.id]();
    if (card.id === 'orrery') console.log('orrery max q-error', d.maxQError.toFixed(3));
    const report = await page.evaluate((c, x) => window.draw(c, x), card, d);
    const shot = await (await page.$('#card')).screenshot();
    await sharp(shot).png({ compressionLevel: 9, palette: false }).toFile(path.join(assets, card.id + '.png'));
    console.log(card.id, JSON.stringify(report), fs.statSync(path.join(assets, card.id + '.png')).size, 'bytes');
    await page.close();
  }
} finally {
  await browser.close();
}
