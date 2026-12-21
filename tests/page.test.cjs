/* Drives the built page in headless Chromium.
 *   node --test tests/page.test.cjs                 # tests dist/life3d.html
 *   LIFE_HTML=other.html node --test tests/page.test.cjs
 * Needs Playwright with Chromium (npm install --no-save playwright && npx playwright install chromium). */
'use strict';
const { describe, test, before, after } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

const ROOT = path.join(__dirname, '..');
const PAGE = pathToFileURL(path.resolve(process.env.LIFE_HTML || path.join(ROOT, 'dist', 'life3d.html'))).href;
let browser;
before(async () => { browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] }); });
after(async () => { await browser.close(); });

/** Open the page with given settings. Records the last value of each float uniform, and NaNs sent to the GPU. */
async function open(t, settings = {}, query = '') {
  const page = await browser.newPage({ viewport: { width: 760, height: 480 } });
  t.after(() => page.close());
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.addInitScript((s) => {
    localStorage.setItem('life3d.v2', JSON.stringify(s));
    const G = WebGL2RenderingContext.prototype;
    const names = new WeakMap();
    window.__uniforms = {}; window.__nans = 0;
    const loc = G.getUniformLocation, u1 = G.uniform1f, sub = G.bufferSubData;
    G.getUniformLocation = function (p, n) { const l = loc.call(this, p, n); if (l) names.set(l, n); return l; };
    G.uniform1f = function (l, v) { if (l) window.__uniforms[names.get(l)] = v; return u1.call(this, l, v); };
    G.bufferSubData = function (a, o, d, ...r) {
      if (d instanceof Float32Array) for (let i = 0; i < d.length; i += 10) if (d[i + 3] !== d[i + 3] || d[i + 5] !== d[i + 5]) window.__nans++;
      return sub.call(this, a, o, d, ...r);
    };
  }, { orbit: false, support: false, field: false, glow: false, sides: { 2: 48, 3: 32, 4: 12 }, hyCap: 12000, ...settings });
  await page.goto(PAGE + query);
  await page.waitForFunction(() => window.__life);
  page.errors = errors;
  return page;
}
const frames = (page, n = 3) => page.evaluate((k) => new Promise((ok) => {
  const f = () => (k-- > 0 ? requestAnimationFrame(f) : ok());
  f();
}), n);

describe('page', { concurrency: 4 }, () => {
for (const spaces of [['1', '2', '3'], ['4', '5', '6'], ['7', '8', '9'], ['10', '11'], ['h']]) {
  test(`every view starts, steps and draws without errors in ${spaces.join(', ')}`, async (t) => {
    const page = await open(t, { hyCap: 12000 });
    for (const space of spaces) {
      await page.evaluate((s) => window.__life.setSpace(s), space);
      const views = await page.locator('#seg-view button').count();
      for (let v = 0; v < Math.max(1, views); v++) {
        const st = await page.evaluate((k) => {
          const b = document.querySelectorAll('#seg-view button')[k];
          if (b) b.click();
          window.__life.reseed(); window.__life.manualStep();
          return window.__life.stats();
        }, v);
        assert.ok(st.gen >= 1 && st.alive > 0, `space ${space} view ${v}`);
        await frames(page, 2);
      }
    }
    assert.deepEqual(page.errors, []);
  });
}

test('rule notation', async (t) => {
  const page = await open(t);
  const parse = (text, K) => page.evaluate(([s, k]) => window.__life.parseRule(s, k), [text, K]);
  assert.deepEqual(await parse('B6/S567', 26), { b: [[6, 6]], s: [[5, 5], [6, 6], [7, 7]] });
  assert.deepEqual(await parse('b10,11 / s12-14', 26), { b: [[10, 10], [11, 11]], s: [[12, 14]] });
  assert.deepEqual(await parse('B.25-.5/S', 8), { b: [[2, 3]], s: [] });
  for (const bad of ['B0/S23', 'B27/S1-27', 'B5-3/S2', 'hello']) assert.equal(await parse(bad, 26), null, bad);
});

test('the rule dice never writes a count that reads back as two digits', async (t) => {
  const page = await open(t);
  // "S12" means 1 and 2, so a lone two-digit count has to be written as a range.
  const bad = await page.evaluate(() => {
    const out = [];
    for (let i = 0; i < 400; i++) {
      document.getElementById('btn-rule-random').click();
      const s = document.getElementById('rule-text').value;
      if (/[BS]\d\d(\/|$)/.test(s)) out.push(s);
    }
    return out;
  });
  assert.deepEqual(bad, []);
});

test('the rule shown is the rule that runs, also where there are no presets', async (t) => {
  const page = await open(t, { vonNeumann: { 8: false } }, '?d=8');
  const shown = () => page.locator('#rule-text').inputValue();
  const a = await shown();
  await page.evaluate(() => window.__life.toggle('floor'));
  assert.equal(await shown(), a);
});

test('a rule error goes away with the bad rule', async (t) => {
  const page = await open(t);
  await page.locator('#rule-text').fill('nonsense');
  await page.locator('#rule-text').press('Enter');
  assert.notEqual(await page.locator('#rule-err').textContent(), '');
  await page.keyboard.press('4');
  assert.notEqual(await page.locator('#rule-text').inputValue(), 'nonsense');
  assert.equal(await page.locator('#rule-err').textContent(), '');
  assert.equal(await page.locator('#rule-text.bad').count(), 0);
});

test('a tap in draw mode paints under the finger', async (t) => {
  const page = await open(t);
  const alive = await page.evaluate(() => {
    const L = window.__life; L.setDraw(true); document.getElementById('btn-play').click(); document.getElementById('btn-clear').click();
    const c = document.getElementById('view');
    const ev = (type) => c.dispatchEvent(new PointerEvent(type, { pointerId: 7, pointerType: 'touch', button: 0, clientX: 400, clientY: 240, bubbles: true }));
    c.setPointerCapture = () => {};
    ev('pointerdown'); ev('pointerup'); ev('pointerleave');
    return L.stats().alive;
  });
  assert.ok(alive > 0);
});

test('a cancelled pointer lets go of the camera', async (t) => {
  const page = await open(t);
  const [a, b] = await page.evaluate(() => {
    const c = document.getElementById('view');
    c.setPointerCapture = () => {};
    const ev = (type, x) => c.dispatchEvent(new PointerEvent(type, { pointerId: 7, button: 0, clientX: x, clientY: 240 }));
    ev('pointerdown', 500); ev('pointermove', 520); ev('pointercancel', 520);
    const y = window.__life.cam.yaw;
    ev('pointermove', 620);
    return [y, window.__life.cam.yaw];
  });
  assert.equal(a, b);
});

test('shortcuts still work after moving a slider', async (t) => {
  const page = await open(t);
  await page.locator('#speed').focus();
  await page.keyboard.press('Space');
  assert.equal(await page.locator('#btn-play').textContent(), 'Play');
  // The arrows belong to the slider.
  const gen = await page.evaluate(() => window.__life.stats().gen);
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.evaluate(() => window.__life.stats().gen), gen);
  assert.equal(await page.locator('#speed').inputValue(), '11');
});

test('going inside H³ keeps looking the same way', async (t) => {
  const page = await open(t, { hyCap: 12000 }, '?space=h&view=ball');
  for (const yaw of [0, 0.6, 2.2]) {
    const { cam, fly } = await page.evaluate((y) => {
      const L = window.__life; L.setView('ball'); L.cam.yaw = y; L.cam.pitch = 0; L.setView('inside');
      return { cam: { ...L.cam }, fly: { ...L.fly } };
    }, yaw);
    // The orbit camera looks along (-sin, -cos) of its yaw, the fly camera along (sin, -cos).
    const d = -Math.sin(cam.yaw) * Math.sin(fly.yaw) + Math.cos(cam.yaw) * Math.cos(fly.yaw);
    assert.ok(d > 0.99, `yaw ${yaw}: cos of the turn is ${d.toFixed(2)}`);
  }
});

test('legends match the shader palettes', async (t) => {
  const page = await open(t, { color: 'flow' });
  const at = (deg) => page.evaluate((a) => {
    const m = [...document.getElementById('legend').style.background.matchAll(/rgb\((\d+), (\d+), (\d+)\) ([\d.]+)deg/g)];
    const e = m.find((q) => Math.abs(q[4] - a) < 0.1);
    return [1, 2, 3].map((k) => Number(e[k]));
  }, deg);
  // conic-gradient(from 90deg) starts at the right and runs clockwise, so 90deg is down and 270deg is up.
  // The shader gives "up" hue(0.25): green well above blue.
  const up = await at(270), down = await at(90);
  assert.ok(up[1] > up[2] + 100, `up is ${up}`);
  assert.ok(down[2] > down[1] + 100, `down is ${down}`);
  // height: pal(0.72 - 0.62 h) is green at the bottom, blue half way, red-pink at the top.
  await page.evaluate(() => window.__life.setColor('height'));
  const stops = await page.evaluate(() => [...document.getElementById('legend').style.background.matchAll(/rgb\((\d+), (\d+), (\d+)\)/g)].map((m) => m.slice(1).map(Number)));
  const lead = (c) => c.indexOf(Math.max(...c));
  assert.deepEqual([lead(stops[0]), lead(stops[stops.length - 1])], [1, 0]);
});

test('trail particles never leave the flow field', async (t) => {
  // Positions are stored as f32, where the largest values below the side round up to it.
  const page = await open(t);
  await page.evaluate(() => { const r = Math.random; Math.random = () => 1 - 1e-9; window.__life.setSpace('4'); Math.random = r; });
  await frames(page, 6);
  assert.equal(await page.evaluate(() => window.__nans), 0);
});

test('sound: a changing world plays notes of the scale, a still one is silent', async (t) => {
  const page = await open(t, { speed: 20, shape: 1 });
  await page.evaluate(() => {
    window.__notes = [];
    const start = OscillatorNode.prototype.start;
    OscillatorNode.prototype.start = function (at) { if (this.type === 'sine') window.__notes.push(this.frequency.value); return start.call(this, at); };
  });
  const playFor = (ms) => page.evaluate((k) => new Promise((ok) => { window.__notes.length = 0; setTimeout(() => ok(window.__notes.slice()), k); }), ms);
  assert.deepEqual(await playFor(500), [], 'sound starts off');
  await page.keyboard.press('m');
  for (const space of ['3', '1', '5', 'h']) {   // cubes, history stack, shadow, honeycomb
    await page.evaluate((s) => { window.__life.setSpace(s); window.__life.reseed(); }, space);
    const notes = await playFor(4000);
    assert.ok(notes.length > 0, `space ${space} is silent`);
    for (const f of notes) {
      const semis = 12 * Math.log2(f / 110);
      assert.ok([0, 3, 5, 7, 10].includes(Math.round(semis) % 12) && Math.abs(semis - Math.round(semis)) < 0.01, `${f} Hz`);
    }
  }
  await page.evaluate(() => { window.__life.applyRuleText('B/S0-6', false); });   // nobody is born
  await playFor(1000);
  assert.deepEqual(await playFor(1000), []);
  assert.deepEqual(page.errors, []);
});

}); // describe

test('dist and deploy are built from web/', () => {
  const read = (...p) => fs.readFileSync(path.join(ROOT, ...p), 'utf8');
  const dist = read('dist', 'life3d.html');
  assert.ok(dist.includes(read('web', 'app.js')), 'dist/life3d.html is stale: run python3 build.py');
  assert.equal(read('deploy', 'index.html'), dist);
});
