/* Records docs/life.gif from the built page: node docs/gif.cjs
 * The page's clock is stepped by hand, one frame at a time, so a slow machine
 * records the same smooth film. Needs Playwright with Chromium, and ffmpeg. */
'use strict';
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

const FPS = 10, SECONDS = 2.6, WARM = 60;
const SCENES = [
  ['3D', '?d=3&color=neon', { sides: { 3: 64 }, rules: { m3: 'B6/S567' }, trailN: 0.2 }],
  ['2D, its past below it', '?d=2&view=stack&color=neon', { sides: { 2: 64 }, speed: 30, trails: false }],
  ['4D, coloured by the 4th axis', '?d=4&view=shadow&color=w', { trails: false }],
  ['H³, from outside', '?space=h&view=ball&color=neon', { hyCap: 12000 }],
  ['H³, from inside', '?space=h&view=inside&color=neon', { hyCap: 12000 }],
];

(async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'life-gif-'));
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const n = Math.round(FPS * SECONDS);
  await Promise.all(SCENES.map(async ([label, query, settings], k) => {
    const page = await browser.newPage({ viewport: { width: 480, height: 310 } });
    page.on('pageerror', (e) => { throw e; });
    await page.addInitScript((s) => {
      localStorage.setItem('life3d.v2', JSON.stringify(s));
      let seed = 7, now = 0, queue = [];
      Math.random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
      // Warm-up frames are not drawn: a software renderer would fall far behind.
      const G = WebGL2RenderingContext.prototype;
      for (const f of ['drawArrays', 'drawArraysInstanced']) {
        const draw = G[f];
        G[f] = function (...a) { if (window.__show) draw.apply(this, a); };
      }
      performance.now = () => now;
      window.requestAnimationFrame = (f) => queue.push(f);
      window.__tick = (ms) => { now += ms; const q = queue; queue = []; for (const f of q) f(now); };
    }, { orbit: true, floor: false, speed: 6, ...settings });
    await page.goto(pathToFileURL(path.join(__dirname, '..', 'dist', 'life3d.html')).href + query);
    await page.waitForFunction(() => window.__life);
    await page.evaluate((text) => {
      document.body.classList.add('hide-ui');
      const el = document.createElement('div');
      el.textContent = text;
      el.style.cssText = 'position:fixed;left:16px;bottom:12px;font-size:15px;color:#e7eaff';
      document.body.appendChild(el);
    }, label);
    for (let i = 0; i < WARM; i++) await page.evaluate((ms) => window.__tick(ms), 1000 / FPS);
    await page.evaluate(() => { window.__show = true; });
    for (let i = 0; i < n; i++) {
      await page.evaluate((ms) => window.__tick(ms), 1000 / FPS);
      await page.screenshot({ path: path.join(dir, `${String(k * n + i).padStart(4, '0')}.png`) });
    }
  }));
  await browser.close();
  const out = path.join(__dirname, 'life.gif');
  execFileSync('ffmpeg', ['-v', 'error', '-y', '-framerate', String(FPS), '-i', path.join(dir, '%04d.png'), '-vf',
    'split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle', out]);
  fs.rmSync(dir, { recursive: true });
  console.log(`wrote docs/life.gif: ${(fs.statSync(out).size / 1024).toFixed(0)} KiB`);
})();
