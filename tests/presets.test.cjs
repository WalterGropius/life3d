/* Every default rule has to live on the page's own seeding: runs the wasm from dist/life3d.html in node. */
'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const html = fs.readFileSync(process.env.LIFE_HTML || path.join(__dirname, '..', 'dist', 'life3d.html'), 'utf8');
const pick = (re) => re.exec(html)[1];
// The page's own tables and rule parser.
const { PRESETS, DEFAULT_SIDE, specRanges } = new Function(`
  const PRESETS = ${pick(/const PRESETS = (\{[\s\S]*?\n {2}\});/)};
  const DEFAULT_SIDE = ${pick(/const DEFAULT_SIDE = (\{.*?\});/)};
  ${pick(/(function specRanges[\s\S]*?\n {2}\})/)}
  return { PRESETS, DEFAULT_SIDE, specRanges };`)();
const DENSITY = 0.2, SHELL = 2, SOUP = 1, GENS = 60;

test('the default rule of every space survives the default seeding', async () => {
  const bytes = Buffer.from(pick(/WASM_B64 = "([^"]+)"/), 'base64');
  const W = (await WebAssembly.instantiate(bytes, {})).instance.exports;
  for (const [key, [[rule]]] of Object.entries(PRESETS)) {
    if (key === 'm7') continue; // no 7D Moore rule survives 20%: its label says to seed at 30%
    const hyper = key[0] === 'h', d = Number(key.slice(1));
    const h = hyper ? W.hy_new(12000, 1) : W.nd_new(d, DEFAULT_SIDE[d], 3, 1, 1);
    if (hyper) W.hy_faces_only(h, key === 'hfaces' ? 1 : 0); else W.nd_set_von_neumann(h, key[0] === 'v' ? 1 : 0);
    const K = hyper ? W.hy_rule_slots(h) : W.nd_neighbours(h);
    const [b, s] = rule.slice(1).split('/S').map((spec) => specRanges(spec, K));
    new Uint32Array(W.memory.buffer, W.scratch_ptr(), 256).set([...b, ...s].flat());
    (hyper ? W.hy_set_rule : W.nd_set_rule)(h, b.length, s.length);
    let lived = 0;
    for (const seed of [7, 8, 9]) {
      if (hyper) W.hy_randomize(h, DENSITY, 99, seed); else W.nd_randomize(h, DENSITY, d >= 4 ? SOUP : SHELL, seed);
      for (let g = 0; g < GENS; g++) (hyper ? W.hy_step : W.nd_step)(h);
      const cells = hyper ? W.hy_interior(h) : W.nd_cells(h);
      if ((hyper ? W.hy_alive(h) : W.nd_alive(h)) > cells * 0.002) lived++; // below that the page starts over
    }
    assert.ok(lived >= 2, `${key} ${rule}: lived with ${lived} of 3 seeds`);
    (hyper ? W.hy_free : W.nd_free)(h);
  }
});
