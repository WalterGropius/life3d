/* Main-thread cost of a frame, measured in headless Chromium.
 *   node tests/bench.cjs [page.html] [filter]
 * The GL draw calls are stubbed out: this times our own code (sim, flow, draw
 * lists, particles, picking, uploads), not the software rasterizer. Reports the
 * time inside each animation frame, and the JS garbage made per frame. */
'use strict';
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

const file = process.argv[2] || path.join(__dirname, '..', 'dist', 'life3d.html');
const only = process.argv[3];
const FRAMES = 240;
const base = { support: false, orbit: true, density: 0.2, shape: 1, speed: 10 };
const CASES = [
  ['3D 96³, 10 gen/s', '?d=3', {}],
  ['3D 96³, 60 gen/s, foam', '?d=3', { speed: 60, foam: true }],
  ['3D 160³, 10 gen/s', '?d=3', { sides: { 3: 160 } }],
  ['3D 32³, max trails', '?d=3', { sides: { 3: 32 }, trailN: 1, trailLen: 24 }],
  ['3D 96³, boids', '?d=3', { boids: true }],
  ['2D 160² stack', '?d=2&view=stack', { sides: { 2: 160 } }],
  ['4D unfold, hover', '?d=4&view=unfold', { hover: true }],
  ['11D unfold, hover, paused', '?d=11&view=unfold', { hover: true, paused: true }],
  ['H³ 30k, hover', '?space=h&view=ball', { hover: true }],
];

(async () => {
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  console.log('case'.padEnd(28), 'mean ms', ' p50 ms', ' p95 ms', 'garbage kB/frame');
  for (const [name, query, opts] of CASES) {
    if (only && !name.includes(only)) continue;
    const { hover, paused, ...settings } = opts;
    const page = await browser.newPage({ viewport: { width: 1000, height: 640 } });
    await page.addInitScript((s) => {
      localStorage.setItem('life3d.v2', JSON.stringify(s));
      const G = WebGL2RenderingContext.prototype;
      G.drawArrays = G.drawArraysInstanced = () => {};
      const raf = window.requestAnimationFrame.bind(window);
      window.__ms = [];
      window.requestAnimationFrame = (f) => raf((now) => { const t = performance.now(); f(now); window.__ms.push(performance.now() - t); });
    }, { ...base, ...settings });
    await page.goto(pathToFileURL(path.resolve(file)).href + query);
    await page.waitForFunction(() => window.__life && window.__ms.length > 20);
    if (paused) await page.evaluate(() => document.getElementById('btn-play').click());
    if (hover) await page.mouse.move(640, 300);
    await page.waitForFunction(() => window.__ms.length > 60);
    const cdp = await page.context().newCDPSession(page);
    await cdp.send('HeapProfiler.startSampling', { samplingInterval: 4096, includeObjectsCollectedByMajorGC: true, includeObjectsCollectedByMinorGC: true });
    const n0 = await page.evaluate(() => window.__ms.splice(0).length * 0);
    await page.waitForFunction((n) => window.__ms.length >= n, FRAMES + n0, { timeout: 60000, polling: 250 });
    const ms = await page.evaluate(() => window.__ms.slice());
    const { profile } = await cdp.send('HeapProfiler.stopSampling');
    const top = {};
    let bytes = 0;
    (function walk(n) {
      if (/life3d|main|file:/.test(n.callFrame.url)) { bytes += n.selfSize; top[n.callFrame.functionName || '(anon)'] = (top[n.callFrame.functionName || '(anon)'] || 0) + n.selfSize; }
      n.children.forEach(walk);
    })(profile.head);
    const sorted = ms.slice().sort((a, b) => a - b);
    const q = (p) => sorted[Math.floor(p * (sorted.length - 1))].toFixed(2).padStart(7);
    console.log(name.padEnd(28), (ms.reduce((a, b) => a + b, 0) / ms.length).toFixed(2).padStart(7), q(0.5), q(0.95), (bytes / ms.length / 1024).toFixed(1).padStart(8),
      process.env.TOP ? Object.entries(top).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([k, v]) => `${k}:${(v / ms.length / 1024).toFixed(1)}`).join(' ') : '');
    await page.close();
  }
  await browser.close();
})();
