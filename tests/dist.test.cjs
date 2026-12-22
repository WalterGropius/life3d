/* The committed page has to be the one build.py makes from web/. */
'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const read = (...p) => fs.readFileSync(path.join(__dirname, '..', ...p), 'utf8');

test('dist and deploy are built from web/', () => {
  const dist = read('dist', 'life3d.html');
  // The wasm differs from compiler to compiler, so compare all but that.
  const [head, tail] = read('web', 'index.html').replace('/*__APP_JS__*/', () => read('web', 'app.js')).split('__WASM_BASE64__');
  assert.ok(dist.startsWith(head) && dist.endsWith(tail), 'dist/life3d.html is stale: run python3 build.py');
  assert.equal(read('deploy', 'index.html'), dist, 'deploy/index.html differs from dist/life3d.html');
});
