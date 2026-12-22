/* N-D Life: browser front end.
 * The simulations are Rust compiled to WebAssembly (src/nd.rs, src/display.rs,
 * src/hyper.rs). This script owns the UI, the cameras, input, the particle
 * trails and boids, and the WebGL2 renderer. */
(() => {
  'use strict';

  const FOVY = (45 * Math.PI) / 180;
  const CUBE_SCALE = 0.9;
  const PASS_SOLID = 0;
  const PASS_HOVER = 1;
  const PASS_GLOW = 2;
  const VIEW_ID = { direct: 0, history: 1, slice: 2, shadow: 3, unfold: 4 };
  const BALL_R = 50;          // radius of the hyperbolic ball in world units
  const FRAME_BUDGET_MS = 28; // stop stepping in a frame after this much sim time

  // ---------- spaces, views, sizes ----------
  const SPACES = [...Array.from({ length: 11 }, (_, i) => [String(i + 1), String(i + 1)]), ['h', 'H³']];
  const VIEWS_LOW = [['stack', 'history stack'], ['flat', 'flat']];
  const VIEWS_HIGH = [['shadow', 'shadow'], ['slice', 'slice'], ['unfold', 'unfold']];
  const VIEWS_HYPER = [['ball', 'poincaré ball'], ['klein', 'klein ball'], ['inside', 'inside']];
  const SIDES = {
    1: [128, 256, 512, 1024], 2: [48, 64, 96, 128, 160], 3: [32, 48, 64, 96, 128, 160],
    4: [12, 16, 20, 24, 32, 40, 45], 5: [8, 10, 12, 14, 16, 21], 6: [6, 7, 8, 10, 12],
    7: [5, 6, 7, 8], 8: [4, 5, 6], 9: [4, 5], 10: [4], 11: [4],
  };
  const DEFAULT_SIDE = { 1: 256, 2: 96, 3: 96, 4: 24, 5: 12, 6: 8, 7: 6, 8: 5, 9: 4, 10: 4, 11: 4 };
  const HY_CAPS = [[12000, '12k cubes'], [30000, '30k cubes'], [60000, '60k cubes']];
  const COLORS = [
    ['flow', 'flow'], ['flowmap', 'flow map'], ['speed', 'speed'], ['age', 'age'],
    ['height', 'height'], ['neon', 'neon'], ['w', '4th axis'], ['mono', 'mono'],
  ];
  const COLOR_ID = Object.fromEntries(COLORS.map(([k], i) => [k, i]));

  // Rule presets per space + neighbourhood. Moore keys are 'm<d>', von Neumann 'v<d>',
  // hyperbolic 'hall' (110 neighbours) and 'hfaces' (6). The first entry is the default.
  // The high-dimensional ones come from `cargo run --release --example search`.
  const PRESETS = {
    m1: [['B1/S1', 'rule 90 · Sierpiński'], ['B1/S0', 'rule 18'], ['B1/S01', 'rule 122'], ['B12/S1', 'rule 126-ish']],
    m2: [['B3/S23', 'Life'], ['B36/S23', 'HighLife'], ['B3678/S34678', 'Day & Night'], ['B368/S245', 'Morley'], ['B2/S', 'Seeds'], ['B4678/S35678', 'Anneal']],
    m3: [['B5/S6789', 'lively'], ['B6/S567', '5766'], ['B5/S45', '4555'], ['B4/S5', 'crystal']],
    m4: [['B9-18/S23-39', 'lively'], ['B12-13/S17-31', 'calm'], ['B.11-.23/S.28-.49', 'lively (fractions)']],
    m5: [['B37-43/S42-67', 'lively']],
    m6: [['B86-97/S128-396', 'lively'], ['B63-122/S128-221', 'crystal'], ['B65-91/S200-368', 'flicker (seed at 30%)']],
    m7: [['B.300-.302/S.25-.40', 'knife-edge (seed at 30%)']],
    v1: [['B1/S1', 'rule 90 · Sierpiński'], ['B1/S0', 'rule 18']],
    v2: [['B234/S2', 'coral'], ['B1/S01', 'chaos']],
    v3: [['B34/S23', 'lively'], ['B2/S0', 'sparks']],
    v4: [['B1/S12', 'lively'], ['B2/S01', 'flicker']],
    v5: [['B1/S1-2', 'lively'], ['B1-2/S0-2', 'dense']],
    v6: [['B1-2/S1-3', 'lively'], ['B5/S1-5', 'dense']],
    v7: [['B2/S0-1', 'lively'], ['B1-2/S2-4', 'calm']],
    v8: [['B3-4/S5-9', 'lively'], ['B1/S2-4', 'sparse']],
    v9: [['B6/S2-8', 'lively'], ['B1-2/S4-10', 'sparse']],
    v10: [['B1-3/S6-10', 'lively'], ['B6/S1-7', 'dense']],
    v11: [['B1-2/S5-11', 'lively'], ['B3/S5-9', 'busy']],
    hall: [['B6/S8-14', 'lace'], ['B12-16/S20-45', 'lively'], ['B12-16/S20-35', 'sparse'], ['B18-22/S8-23', 'flicker']],
    hfaces: [['B2/S01', 'sparks'], ['B2-3/S1', 'lace'], ['B2-4/S01', 'busy']],
  };

  const $ = (id) => document.getElementById(id);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const fmt = (n) => Math.round(n).toLocaleString('en-US');
  const randomSeed = () => (Math.random() * 4294967296) >>> 0;

  // ---------- settings: URL > localStorage > defaults ----------
  const Q = new URLSearchParams(location.search);
  const saved = (() => { try { return JSON.parse(localStorage.getItem('life3d.v2') || '{}'); } catch (_) { return {}; } })();
  const state = Object.assign({
    space: '3', ndView: 'shadow', lowView: 'stack', hyView: 'ball', vonNeumann: {}, hyFaces: false,
    sides: {}, hyCap: 30000, rules: {}, color: 'flow',
    running: true, speed: 10, shape: 2, density: 0.2, brush: 2,
    cells: true, field: true, trails: true, boids: false, foam: false, support: true,
    orbit: true, glow: true, floor: true, draw: false, sound: false,
    trailN: 1 / 3, trailLen: 24, trailW: 1.5,
  }, saved);
  if (Q.has('d')) state.space = String(clamp(parseInt(Q.get('d'), 10) || 3, 1, 11));
  if (Q.get('space') === 'h' || Q.has('hyper')) state.space = 'h';
  if (Q.has('color') && COLOR_ID[Q.get('color')] !== undefined) state.color = Q.get('color');
  if (Q.has('view')) {
    const v = Q.get('view');
    if (VIEWS_HIGH.some((e) => e[0] === v)) state.ndView = v;
    if (VIEWS_LOW.some((e) => e[0] === v)) state.lowView = v;
    if (VIEWS_HYPER.some((e) => e[0] === v)) state.hyView = v;
  }
  state.running = true;
  state.draw = false;
  state.sound = false;   // browsers only allow sound after a click or key
  const persist = () => {
    const keep = { ...state };
    delete keep.running; delete keep.draw; delete keep.sound;
    try { localStorage.setItem('life3d.v2', JSON.stringify(keep)); } catch (_) { /* storage blocked */ }
  };

  const isHyper = () => state.space === 'h';
  const dimOf = () => (isHyper() ? 3 : Number(state.space));
  const isVN = () => (state.vonNeumann[state.space] === undefined ? Number(state.space) >= 7 : !!state.vonNeumann[state.space]);
  const ruleKey = () => (isHyper() ? (state.hyFaces ? 'hfaces' : 'hall') : (isVN() ? 'v' : 'm') + state.space);
  const presetsFor = (key) => PRESETS[key] || [];
  const sideOf = (d) => {
    const s = state.sides[d];
    return SIDES[d].includes(s) ? s : DEFAULT_SIDE[d];
  };

  // ---------- rule notation ----------
  // "B5/S6789": single digits. "B10,11/S12-14": comma lists and ranges.
  // "B.25-.39/S.25-.45": fractions of the neighbourhood, [a, b) like the 2D Life Flow.
  function specRanges(spec, K) {
    if (spec === '') return [];
    const out = [];
    const tokens = /[.,-]/.test(spec) ? spec.split(',') : spec.split('');
    for (const tok of tokens) {
      const m = /^(\d*\.?\d+)(?:-(\d*\.?\d+))?$/.exec(tok);
      if (!m) return null;
      const frac = tok.includes('.');
      if (frac) {
        const a = parseFloat(m[1]);
        if (!(a >= 0 && a <= 1)) return null;
        if (m[2] === undefined) { const c = Math.round(a * K); out.push([c, c]); continue; }
        const b = parseFloat(m[2]);
        if (!(b > a && b <= 1.0001)) return null;
        const lo = Math.ceil(a * K - 1e-9);
        const hi = Math.min(K, Math.ceil(b * K - 1e-9) - 1);
        if (hi >= lo) out.push([lo, hi]);
      } else {
        const lo = Number(m[1]);
        const hi = m[2] === undefined ? lo : Number(m[2]);
        if (lo > hi || hi > K) return null;
        out.push([lo, hi]);
      }
    }
    return out;
  }
  function parseRule(text, K) {
    const s = text.replace(/\s+/g, '').toUpperCase();
    const m = /^B([\d.,-]*)\/?S([\d.,-]*)$/.exec(s);
    if (!m) return null;
    const b = specRanges(m[1], K);
    const sv = specRanges(m[2], K);
    if (!b || !sv || b.length + sv.length > 120) return null;
    if (b.some(([lo]) => lo === 0)) return null; // B0 fills empty space every step
    return { b, s: sv };
  }
  function randomRuleText(K) {
    const r = Math.random;
    if (K <= 26) {
      const pick = (lo, hi) => lo + Math.floor(r() * (hi - lo + 1));
      const b0 = pick(1, Math.max(1, Math.floor(K / 3)));
      const b1 = Math.min(K, b0 + pick(0, K > 8 ? 2 : 1));
      const s0 = pick(Math.floor(K / 6), Math.floor(K / 2));
      const s1 = Math.min(K, s0 + pick(0, Math.ceil(K / 4)));
      // A lone "12" would read back as 1 and 2, so it is written 12-12.
      const fmtR = (a, b) => (K > 9 ? (a === b && a < 10 ? `${a}` : `${a}-${b}`) : Array.from({ length: b - a + 1 }, (_, i) => a + i).join(''));
      return `B${fmtR(b0, b1)}/S${fmtR(s0, s1)}`;
    }
    const f = (x) => x.toFixed(3).replace(/^0/, '');
    const narrow = K > 1000;
    const bl = 0.08 + r() * 0.3;
    const bw = narrow ? 0.002 + r() * 0.03 : 0.02 + r() * 0.1;
    const sl = 0.05 + r() * 0.35;
    const sw = narrow ? 0.004 + r() * 0.08 : 0.05 + r() * 0.25;
    return `B${f(bl)}-${f(bl + bw)}/S${f(sl)}-${f(Math.min(1, sl + sw))}`;
  }

  // ---------- small vector / matrix helpers ----------
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  function perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2);
    const nf = 1 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
  }
  function lookAt(eye, target, up) {
    const z = norm(sub(eye, target));
    const x = norm(cross(up, z));
    const y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
  }
  function mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      o[c * 4 + r] = s;
    }
    return o;
  }

  // Lorentz matrices for H³: row-major Float64Array(16), metric diag(1, 1, 1, -1).
  const L = {
    I() { const m = new Float64Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; },
    mul(a, b) {
      const o = new Float64Array(16);
      for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
        let s = 0;
        for (let k = 0; k < 4; k++) s += a[r * 4 + k] * b[k * 4 + c];
        o[r * 4 + c] = s;
      }
      return o;
    },
    boost(u, eta) {   // translate along unit spatial u by hyperbolic distance eta
      const m = L.I(), ch = Math.cosh(eta), sh = Math.sinh(eta);
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) m[r * 4 + c] += (ch - 1) * u[r] * u[c];
        m[r * 4 + 3] = sh * u[r];
        m[12 + r] = sh * u[r];
      }
      m[15] = ch;
      return m;
    },
    rot(axis, a) {
      const m = L.I(), c = Math.cos(a), s = Math.sin(a), i = (axis + 1) % 3, j = (axis + 2) % 3;
      m[i * 4 + i] = c; m[i * 4 + j] = -s; m[j * 4 + i] = s; m[j * 4 + j] = c;
      return m;
    },
    // Re-orthonormalize (Gram-Schmidt in the Minkowski metric) so rounding never piles up.
    fix(m) {
      const col = (c) => [m[c], m[4 + c], m[8 + c], m[12 + c]];
      const ip = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2] - a[3] * b[3];
      const cols = [col(0), col(1), col(2), col(3)];
      let t = cols[3];
      const tn = Math.sqrt(Math.max(1e-12, -ip(t, t)));
      t = t.map((v) => v / tn);
      const out = [];
      for (let c = 0; c < 3; c++) {
        let v = cols[c].slice();
        const pt = ip(v, t);
        v = v.map((x, k) => x + pt * t[k]);
        for (const u of out) { const p = ip(v, u); v = v.map((x, k) => x - p * u[k]); }
        const vn = Math.sqrt(Math.max(1e-12, ip(v, v)));
        out.push(v.map((x) => x / vn));
      }
      out.push(t);
      for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) m[r * 4 + c] = out[c][r];
      return m;
    },
    f32ColMajor(m) {
      const o = new Float32Array(16);
      for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[c * 4 + r] = m[r * 4 + c];
      return o;
    },
  };

  // ---------- shaders ----------
  const COLOR_GLSL = `
uniform int uColor;
uniform float uRef;
uniform mat3 uViewRot;
vec3 hue(float t) { return clamp(0.5 + 0.5 * cos(6.2831853 * (t + vec3(0.0, 0.6667, 0.3333))), 0.0, 1.0); }
vec3 pal(float t) { return 0.5 + 0.5 * cos(6.28318 * (vec3(t) + vec3(0.0, 0.33, 0.67))); }
vec3 heat(float t) {
  t = clamp(t, 0.0, 1.0);
  vec3 a = vec3(0.16, 0.05, 0.36), b = vec3(0.72, 0.12, 0.52), c = vec3(1.0, 0.45, 0.12), d = vec3(1.0, 0.95, 0.62);
  return t < 0.33 ? mix(a, b, t / 0.33) : t < 0.66 ? mix(b, c, (t - 0.33) / 0.33) : mix(c, d, (t - 0.66) / 0.34);
}
// The 2D Life Flow palettes, in 3D. "flow": hue is the direction on screen, white is still.
// "flow map": RGB = world x, y, z flow. "speed": heat. Other modes fall back to flow for the haze.
vec3 flowCol(vec3 v, bool live, int mode) {
  float sp = length(v) / uRef;
  if (mode == 1) {
    vec3 c = 0.5 + 0.5 * clamp(v / uRef, -1.0, 1.0);
    return live ? c : c * smoothstep(0.02, 0.35, sp);
  }
  if (mode == 2) return live ? heat(0.12 + sp) : heat(sp) * smoothstep(0.02, 0.4, sp);
  if (mode == 7) return vec3(live ? 0.95 : 0.85 * smoothstep(0.02, 0.5, sp));
  vec3 s = uViewRot * v;
  vec3 h = hue(atan(s.y, s.x) * 0.15915494);
  return live ? mix(vec3(0.86, 0.88, 0.94), h * 1.1, smoothstep(0.08, 0.6, sp)) : h * smoothstep(0.02, 0.5, sp);
}
vec3 unpackFlow(uint w) {
  return vec3(float(int(w << 24u) >> 24), float(int(w << 16u) >> 24), float(int(w << 8u) >> 24)) / 100.0;
}
float easeOutBack(float x) {
  const float c1 = 1.70158;
  const float c3 = c1 + 1.0;
  float y = x - 1.0;
  return 1.0 + c3 * y * y * y + c1 * y * y;
}`;

  // Display voxel -> world position for the N-D views (the unfolded layout nests blocks with gaps).
  const ND_POS_GLSL = `
uniform vec3 uDims;
uniform vec3 uExt;
uniform int uUnfold;
uniform float uSide;
uniform vec4 uPX, uPY, uPZ;
float digits(float c, vec4 P) {
  uint u = uint(c + 0.5);
  uint n = uint(uSide + 0.5);
  float s = 0.0;
  for (int l = 0; l < 4; l++) { s += float(u % n) * P[l]; u /= n; }
  return s;
}
vec3 voxelCoord(uint lin) {
  uint X = uint(uDims.x + 0.5), Y = uint(uDims.y + 0.5);
  return vec3(float(lin % X), float((lin / X) % Y), float(lin / (X * Y)));
}
vec3 voxelWorld(vec3 c) {
  vec3 p = uUnfold == 1 ? vec3(digits(c.x, uPX), digits(c.y, uPY), digits(c.z, uPZ)) : c;
  return p + 0.5 - uExt * 0.5;
}`;

  // Cells of the {4,3,5} honeycomb: each instance fetches its Lorentz matrix from a texture,
  // shrinks the canonical cube a little, moves it by the view and maps it into the ball.
  const HY_GLSL = `
uniform highp sampler2D uMats;
uniform mat4 uLV;
uniform int uModel;   // 0 Poincaré, 1 Klein
uniform float uR, uK;
float mink(vec4 a, vec4 b) { return dot(a.xyz, b.xyz) - a.w * b.w; }
mat4 cellMat(uint i) {
  int t = int(i) * 4;
  return mat4(texelFetch(uMats, ivec2((t) & 1023, (t) >> 10), 0),
              texelFetch(uMats, ivec2((t + 1) & 1023, (t + 1) >> 10), 0),
              texelFetch(uMats, ivec2((t + 2) & 1023, (t + 2) >> 10), 0),
              texelFetch(uMats, ivec2((t + 3) & 1023, (t + 3) >> 10), 0));
}
vec3 toBall(vec4 q) { return (uModel == 0 ? q.xyz / (1.0 + q.w) : q.xyz / q.w) * uR; }
vec3 ballDir(vec4 c, vec4 w) {   // d/de toBall(c + e w)
  if (uModel == 0) return (w.xyz * (1.0 + c.w) - c.xyz * w.w) / ((1.0 + c.w) * (1.0 + c.w));
  return (w.xyz * c.w - c.xyz * w.w) / (c.w * c.w);
}`;

  const ND_CUBE_VS = `#version 300 es
precision highp float;
precision highp int;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;
layout(location = 2) in uint aPacked;
layout(location = 3) in uint aFlow;
uniform mat4 uVP;
uniform float uT, uScale, uShift;
uniform int uMode;   // 0 plain, 1 history stack, 2 shadow
${COLOR_GLSL}
${ND_POS_GLSL}
out vec3 vN; out vec3 vW; out vec3 vFlow; out float vAge; out float vDying; out float vExtra; out float vH; out float vFog;
void main() {
  uint lin = aPacked & 0x3FFFFFu;
  uint lev = (aPacked >> 22u) & 0x7Fu;
  uint dying = (aPacked >> 29u) & 1u;
  vec3 c = voxelCoord(lin);
  vec3 p = voxelWorld(c);
  bool top = uMode != 1 || c.y > uDims.y - 1.5;
  float prog = 1.0;
  if (dying == 1u) prog = 1.0 - uT;
  else if (lev == 1u && uMode != 2 && top) prog = easeOutBack(uT);
  float size = uScale;
  if (uMode == 2) size *= mix(0.32, 1.0, sqrt(float(lev) / 127.0));
  if (uMode == 1) p.y += (1.0 - smoothstep(0.0, 1.0, uT)) * uShift;
  vec3 w = p + aPos * (size * max(prog, 0.0));
  vN = aNrm; vW = w; vAge = float(lev); vDying = float(dying);
  vFlow = unpackFlow(aFlow); vExtra = float(aFlow >> 24u) / 256.0;
  vH = clamp(p.y / max(uExt.y, 1.0) + 0.5, 0.0, 1.0);
  vFog = 0.0;
  gl_Position = uVP * vec4(w, 1.0);
}`;

  const HY_CUBE_VS = `#version 300 es
precision highp float;
precision highp int;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;
layout(location = 2) in uint aPacked;
layout(location = 3) in uint aFlow;
uniform mat4 uVP;
uniform float uT, uScale;
uniform int uSkip;
${COLOR_GLSL}
${HY_GLSL}
out vec3 vN; out vec3 vW; out vec3 vFlow; out float vAge; out float vDying; out float vExtra; out float vH; out float vFog;
void main() {
  uint lin = aPacked & 0x3FFFFFu;
  uint lev = (aPacked >> 22u) & 0x7Fu;
  uint dying = (aPacked >> 29u) & 1u;
  float prog = 1.0;
  if (dying == 1u) prog = 1.0 - uT;
  else if (lev == 1u) prog = easeOutBack(uT);
  float s = uScale * max(prog, 0.0);
  mat4 M = cellMat(lin);
  vec4 corner = vec4(sign(aPos) * uK, 1.0) / sqrt(1.0 - 3.0 * uK * uK);
  vec4 p = mix(vec4(0.0, 0.0, 0.0, 1.0), corner, s);
  p /= sqrt(max(-mink(p, p), 1e-12));
  vec4 q = uLV * (M * p);
  vec4 cq = uLV * M[3];
  vec3 fl = unpackFlow(aFlow);
  vec3 d = ballDir(cq, uLV * (M * vec4(fl, 0.0)));
  float dl = length(d);
  vFlow = dl > 1e-9 ? d / dl * length(fl) : vec3(0.0);
  vec3 w = toBall(q);
  vN = vec3(0.0); vW = w; vAge = float(lev); vDying = float(dying); vExtra = 0.0;
  vH = clamp(toBall(cq).y / uR * 0.5 + 0.5, 0.0, 1.0);
  vFog = log(cq.w + sqrt(max(cq.w * cq.w - 1.0, 0.0)));   // hyperbolic distance from the view centre
  gl_Position = int(lin) == uSkip ? vec4(2.0, 2.0, 2.0, 1.0) : uVP * vec4(w, 1.0);
}`;

  const CUBE_FS = `#version 300 es
precision highp float;
precision highp int;
in vec3 vN; in vec3 vW; in vec3 vFlow; in float vAge; in float vDying; in float vExtra; in float vH; in float vFog;
uniform vec3 uEye;
uniform float uFogN, uHyFog;
uniform int uPass, uDerivN, uHasW;
uniform vec4 uHoverColor;
${COLOR_GLSL}
out vec4 fragColor;
void main() {
  if (uPass == 1) { fragColor = uHoverColor; return; }
  vec3 n = normalize(vN);
  if (uDerivN == 1) {
    n = normalize(cross(dFdx(vW), dFdy(vW)));
    if (dot(n, uEye - vW) < 0.0) n = -n;
  }
  vec3 toEye = uEye - vW;
  float dist = length(toEye);
  vec3 V = toEye / max(dist, 1e-4);
  float fres = pow(1.0 - clamp(abs(dot(n, V)), 0.0, 1.0), 3.0);
  float alive = 1.0 - vDying;
  float fresh = exp(-max(vAge - 1.0, 0.0) * 0.5) * alive;
  int mode = uColor;
  if (mode == 6 && uHasW == 0) mode = 3;
  vec3 base;
  if (vDying > 0.5 && mode >= 3) base = vec3(1.0, 0.2, 0.25);
  else if (mode <= 2 || mode == 7) base = flowCol(vFlow, true, mode);
  else if (mode == 3) base = pal(0.05 + vAge * 0.021);
  else if (mode == 4) base = pal(0.72 - 0.62 * vH);
  else if (mode == 5) base = mix(vec3(0.05, 0.95, 1.0), vec3(1.0, 0.12, 0.75), vH);
  else base = hue(vExtra) * 0.9 + 0.08;
  if (mode >= 3) base = mix(base, vec3(1.0, 0.96, 0.85), fresh * 0.6);
  if (vDying > 0.5 && mode < 3) base *= 0.55;

  if (uPass == 2) { fragColor = vec4(base * (0.05 + 0.6 * fres), 1.0); return; }

  vec3 L1 = normalize(vec3(0.45, 0.85, 0.35));
  vec3 L2 = normalize(vec3(-0.7, 0.3, -0.6));
  float d1 = max(dot(n, L1), 0.0);
  float d2 = max(dot(n, L2), 0.0);
  vec3 hemi = mix(vec3(0.05, 0.035, 0.09), vec3(0.3, 0.35, 0.48), 0.5 + 0.5 * n.y);
  vec3 col = base * (hemi + d1 * vec3(1.0, 0.95, 0.88) * 0.85 + d2 * vec3(0.4, 0.55, 1.0) * 0.25);
  col += base * fres * 0.6;
  if (mode >= 3) col += base * fresh * 0.45;
  float fog = uHyFog > 0.0 ? 1.0 - exp(-max(vFog - 0.6, 0.0) * uHyFog)
                           : 1.0 - exp(-max(dist - uFogN * 0.8, 0.0) * 1.6 / uFogN);
  col = mix(col, vec3(0.015, 0.017, 0.035), clamp(fog, 0.0, 0.94));
  col = 1.0 - exp(-col * 1.6);
  fragColor = vec4(col, 1.0);
}`;

  // Flow haze: a soft additive sprite wherever the field moves.
  const HAZE_VS = `#version 300 es
precision highp float;
precision highp int;
layout(location = 0) in vec2 aCorner;
layout(location = 2) in uint aPacked;
layout(location = 3) in uint aFlow;
uniform mat4 uView, uProj;
uniform int uKind;          // 0 N-D, 1 hyperbolic
uniform float uSize, uHyD;
uniform int uSkip;
${COLOR_GLSL}
${ND_POS_GLSL}
${HY_GLSL}
out vec2 vUV; out vec3 vCol;
void main() {
  uint lin = aPacked & 0x3FFFFFu;
  vec3 fl = unpackFlow(aFlow);
  vec3 c; float size;
  if (uKind == 0) {
    c = voxelWorld(voxelCoord(lin));
    size = uSize;
  } else {
    mat4 M = cellMat(lin);
    vec4 cq = uLV * M[3];
    c = toBall(cq);
    vec4 face = uLV * (M * vec4(sinh(uHyD), 0.0, 0.0, cosh(uHyD)));
    size = length(toBall(face) - c) * 2.0 * uSize;
    vec3 d = ballDir(cq, uLV * (M * vec4(fl, 0.0)));
    fl = length(d) > 1e-9 ? normalize(d) * length(fl) : vec3(0.0);
  }
  int mode = uColor >= 3 && uColor != 7 ? 0 : uColor;
  vCol = flowCol(fl, false, mode);
  vUV = aCorner;
  vec4 vp = uView * vec4(c, 1.0);
  vp.xy += aCorner * size;
  // In the inside view, sprites close to the eye would wash out the screen.
  vCol *= int(lin) == uSkip ? 0.0 : smoothstep(size * 0.5, size * 2.0, -vp.z);
  gl_Position = uProj * vp;
}`;
  const HAZE_FS = `#version 300 es
precision highp float;
in vec2 vUV; in vec3 vCol;
uniform float uGain;
out vec4 o;
void main() {
  float a = exp(-dot(vUV, vUV) * 3.2) - 0.04;
  if (a <= 0.0) discard;
  o = vec4(vCol * a * uGain, 1.0);
}`;

  // Particle trails: one instanced quad per segment, widened in screen space so any width works.
  // The buffer is a ring of uLen frames with uCount segments each; the segment's frame gives its fade.
  const TRAIL_VS = `#version 300 es
precision highp float;
precision highp int;
layout(location = 0) in vec2 aCorner;   // (0..1 along, -1..1 across)
layout(location = 1) in vec3 aP0;
layout(location = 2) in vec3 aP1;
layout(location = 3) in vec4 aVelA;
uniform mat4 uVP;
uniform vec2 uRes;
uniform float uWidth, uGain;
uniform int uHead, uLen, uCount;
${COLOR_GLSL}
out vec4 vC; out float vSide; out float vHW;
void main() {
  vC = vec4(0.0); vSide = 0.0; vHW = 0.0;
  vec4 A = uVP * vec4(aP0, 1.0), B = uVP * vec4(aP1, 1.0);
  int back = (uHead - gl_InstanceID / uCount + uLen) % uLen;
  float a = aVelA.w * (1.0 - float(back) / float(uLen - 1));
  if (a <= 0.0 || A.w < 0.05 || B.w < 0.05) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec2 sa = A.xy / A.w * 0.5 * uRes, sb = B.xy / B.w * 0.5 * uRes, d = sb - sa;
  float len = length(d);
  vec2 dir = len > 1e-3 ? d / len : vec2(1.0, 0.0), nr = vec2(-dir.y, dir.x);
  vHW = 0.5 * max(uWidth, 1.0);
  float h = vHW + 1.0;
  vSide = aCorner.y * h;
  int mode = uColor >= 3 && uColor != 7 ? 0 : uColor;
  vec3 c = mode == 7 ? vec3(0.8) : flowCol(aVelA.xyz, true, mode);
  vC = vec4(c, 1.0) * a * uGain * min(uWidth, 1.0) * smoothstep(0.02, 0.25, length(aVelA.xyz) / uRef);
  vec4 clip = mix(A, B, aCorner.x);
  vec2 pix = mix(sa, sb, aCorner.x) + dir * (aCorner.x - 0.5) + nr * vSide;
  gl_Position = vec4(pix / (0.5 * uRes) * clip.w, clip.z, clip.w);
}`;
  const TRAIL_FS = `#version 300 es
precision highp float;
in vec4 vC; in float vSide; in float vHW;
out vec4 o;
void main() { o = vC * clamp(vHW + 0.5 - abs(vSide), 0.0, 1.0); }`;

  const FLOOR_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aXZ;
uniform mat4 uVP;
uniform float uSize;
uniform float uY;
out vec3 vW;
void main() {
  vec3 w = vec3(aXZ.x * uSize, uY, aXZ.y * uSize);
  vW = w;
  gl_Position = uVP * vec4(w, 1.0);
}`;
  const FLOOR_FS = `#version 300 es
precision highp float;
in vec3 vW;
uniform float uN, uCell;
out vec4 fragColor;
void main() {
  vec2 g = vW.xz / uCell;
  vec2 dd = abs(fract(g + 0.5) - 0.5) / max(fwidth(g), vec2(1e-4));
  float line = 1.0 - clamp(min(dd.x, dd.y), 0.0, 1.0);
  float r = length(vW.xz) / uN;
  float fade = exp(-r * r * 1.6);
  vec3 col = mix(vec3(0.08, 0.10, 0.2), vec3(0.42, 0.62, 1.0), line);
  fragColor = vec4(col, (0.06 + 0.32 * line) * fade);
}`;
  const LINE_VS = `#version 300 es
layout(location = 0) in vec3 aPos;
uniform mat4 uVP;
void main() { gl_Position = uVP * vec4(aPos, 1.0); }`;
  const LINE_FS = `#version 300 es
precision highp float;
uniform vec4 uCol;
out vec4 fragColor;
void main() { fragColor = uCol; }`;

  // ---------- geometry ----------
  function cubeVertices() {
    const out = [];
    for (let axis = 0; axis < 3; axis++) {
      for (const sgn of [-1, 1]) {
        const nrm = [0, 0, 0];
        nrm[axis] = sgn;
        const a = (axis + 1) % 3;
        const b = (axis + 2) % 3;
        const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([ua, vb]) => {
          const p = [0, 0, 0];
          p[axis] = sgn * 0.5; p[a] = ua * 0.5; p[b] = vb * 0.5;
          return p;
        });
        const order = sgn > 0 ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2];
        for (const i of order) out.push(...corners[i], ...nrm);
      }
    }
    return new Float32Array(out);
  }
  function boxEdges(ext) {
    const [hx, hy, hz] = ext.map((v) => v / 2);
    const c = [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz], [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]];
    const e = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
    const v = [];
    for (const [a, b] of e) v.push(...c[a], ...c[b]);
    return new Float32Array(v);
  }
  function ballCircles(r) {
    const v = [];
    const seg = 96;
    for (let axis = 0; axis < 3; axis++) {
      for (let k = 0; k < seg; k++) {
        for (const t of [k, k + 1]) {
          const a = (t / seg) * Math.PI * 2;
          const p = [0, 0, 0];
          p[(axis + 1) % 3] = Math.cos(a) * r;
          p[(axis + 2) % 3] = Math.sin(a) * r;
          v.push(...p);
        }
      }
    }
    return new Float32Array(v);
  }

  // ---------- runtime state ----------
  const cam = { yaw: 0.6, pitch: 0.38, dist: 200, target: [0, 0, 0] };
  const fly = { yaw: 0, pitch: 0 };
  const ptr = { x: 0, y: 0, inside: false, down: false, button: -1, moved: false, sx: 0, sy: 0, lx: 0, ly: 0, orbiting: false, panning: false, painted: false };
  const keys = new Set();
  const NO_HOVER = { place: -1, hit: -1 };

  let W = null;           // wasm exports
  let world = null;       // the current simulation, see buildNd / buildHyper
  let sinceStep = 0;
  let shiftAnim = 0;
  let lastNow = performance.now();
  let fps = 60;
  let stepMs = 0;
  let hudT = 0;
  let hover = NO_HOVER;
  let dirty = true;       // draw lists changed in wasm; upload them
  let time = 0;

  const mem = () => W.memory.buffer;
  const u32 = (ptr, n) => new Uint32Array(mem(), ptr, n);

  async function main() {
    const canvas = $('view');
    const gl = canvas.getContext('webgl2', { antialias: true, powerPreference: 'high-performance' });
    if (!gl) throw new Error('This browser has no WebGL2, which the renderer needs.');

    const bin = atob(WASM_B64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    W = (await WebAssembly.instantiate(bytes, {})).instance.exports;
    const HY_K = W.hy_corner_klein();
    const HY_D = W.hy_inradius();

    // ---------- GL helpers ----------
    function compile(type, src) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) + '\n' + src.split('\n').slice(0, 3).join('\n'));
      return s;
    }
    function program(vs, fs) {
      const p = gl.createProgram();
      gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
      gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      const u = {};
      const count = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
      for (let i = 0; i < count; i++) {
        const info = gl.getActiveUniform(p, i);
        u[info.name.replace(/\[0\]$/, '')] = gl.getUniformLocation(p, info.name);
      }
      return { p, u };
    }
    const P = {
      nd: program(ND_CUBE_VS, CUBE_FS),
      hy: program(HY_CUBE_VS, CUBE_FS),
      haze: program(HAZE_VS, HAZE_FS),
      trail: program(TRAIL_VS, TRAIL_FS),
      floor: program(FLOOR_VS, FLOOR_FS),
      line: program(LINE_VS, LINE_FS),
    };

    const cubeBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, cubeBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cubeVertices(), gl.STATIC_DRAW);
    const quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const stripBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, stripBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, -1, 1, -1, 0, 1, 1, 1]), gl.STATIC_DRAW);

    // Growable dynamic buffers.
    function dynBuf() { return { buf: gl.createBuffer(), cap: 0 }; }
    function upload(b, data) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b.buf);
      if (data.byteLength > b.cap) {
        b.cap = Math.max(data.byteLength, Math.ceil(b.cap * 1.5), 1024);
        gl.bufferData(gl.ARRAY_BUFFER, b.cap, gl.DYNAMIC_DRAW);
      }
      if (data.byteLength) gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
    }
    const instB = dynBuf();
    const hazeB = dynBuf();
    const hoverB = dynBuf();
    const trailB = dynBuf();

    function instAttribs(b) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b.buf);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribIPointer(2, 1, gl.UNSIGNED_INT, 8, 0);
      gl.vertexAttribDivisor(2, 1);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_INT, 8, 4);
      gl.vertexAttribDivisor(3, 1);
    }
    function cubeVAO(b) {
      upload(b, new Uint32Array(2));
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, cubeBuf);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
      instAttribs(b);
      gl.bindVertexArray(null);
      return vao;
    }
    const cubeVA = cubeVAO(instB);
    const hoverVA = cubeVAO(hoverB);
    upload(hazeB, new Uint32Array(2));
    const hazeVA = gl.createVertexArray();
    gl.bindVertexArray(hazeVA);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    instAttribs(hazeB);
    upload(trailB, new Float32Array(10));
    const trailVA = gl.createVertexArray();
    gl.bindVertexArray(trailVA);
    gl.bindBuffer(gl.ARRAY_BUFFER, stripBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, trailB.buf);
    for (const [loc, size, off] of [[1, 3, 0], [2, 3, 12], [3, 4, 24]]) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 40, off);
      gl.vertexAttribDivisor(loc, 1);
    }
    const quadVA = gl.createVertexArray();
    gl.bindVertexArray(quadVA);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    const lineBuf = gl.createBuffer();
    const lineVA = gl.createVertexArray();
    gl.bindVertexArray(lineVA);
    gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    let lineCount = 0;
    function uploadLines(v) {
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
      gl.bufferData(gl.ARRAY_BUFFER, v, gl.STATIC_DRAW);
      lineCount = v.length / 3;
    }
    const matTex = gl.createTexture();

    // ======================================================== worlds
    function freeWorld() {
      if (!world) return;
      if (world.kind === 'nd') W.nd_free(world.h); else W.hy_free(world.h);
      world = null;
    }

    function setRuleIn(text) {
      const K = world.kind === 'nd' ? W.nd_neighbours(world.h) : W.hy_rule_slots(world.h);
      const r = parseRule(text, K);
      if (!r) return false;
      const s = u32(W.scratch_ptr(), 256);
      const all = [...r.b, ...r.s];
      for (let i = 0; i < all.length; i++) { s[2 * i] = all[i][0]; s[2 * i + 1] = all[i][1]; }
      if (world.kind === 'nd') W.nd_set_rule(world.h, r.b.length, r.s.length);
      else W.hy_set_rule(world.h, r.b.length, r.s.length);
      return true;
    }
    // Without presets (Moore in 8D and up) the default is a random rule, drawn once so the panel shows the one that runs.
    const drawnRules = {};
    const defaultRule = () => {
      const key = ruleKey(), p = presetsFor(key)[0];
      return p ? p[0] : drawnRules[key] || (drawnRules[key] = randomRuleText(neighbourCount()));
    };
    const currentRule = () => state.rules[ruleKey()] || defaultRule();
    const neighbourCount = () => {
      if (isHyper()) return state.hyFaces ? 6 : 110;
      const d = dimOf();
      return isVN() ? 2 * d : 3 ** d - 1;
    };

    // Unfolded layout: block spacing per level, and the extent of each axis.
    function unfoldGeometry(d, n) {
      const levels = [0, 0, 0];
      for (let k = 0; k < d; k++) levels[k % 3]++;
      const P = [];
      const ext = [];
      for (let a = 0; a < 3; a++) {
        const p = [1, 0, 0, 0];
        for (let l = 1; l < levels[a]; l++) p[l] = n * p[l - 1] + Math.max(1, 0.35 * n * p[l - 1]);
        P.push(p);
        let e = 1;
        for (let l = 0; l < levels[a]; l++) e += (n - 1) * p[l];
        ext.push(e);
      }
      return { P, ext };
    }

    function buildNd() {
      freeWorld();
      const d = dimOf();
      const n = sideOf(d);
      const viewName = d <= 2 ? 'history' : d === 3 ? 'direct' : state.ndView;
      const depth = d === 1 ? 256 : d === 2 ? (state.lowView === 'flat' ? 1 : Math.min(96, Math.floor(4194304 / (n * n)))) : 1;
      const flat = d <= 2 && state.lowView === 'flat';
      const h = W.nd_new(d, n, VIEW_ID[viewName], d === 1 && flat ? 1 : depth, randomSeed());
      W.nd_set_von_neumann(h, isVN() ? 1 : 0);
      const dims = [0, 1, 2].map((a) => W.nd_disp_dim(h, a));
      const unfold = viewName === 'unfold';
      const geo = unfold ? unfoldGeometry(d, n) : { P: [[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], ext: dims.slice() };
      world = {
        kind: 'nd', h, d, n, viewName, unfold, dims, P: geo.P, ext: geo.ext,
        flowScale: W.nd_flow_scale(h), fdims: [0, 1, 2].map((a) => W.nd_flow_dim(h, a)),
        slice: Array(11).fill(Math.floor(n / 2)),
        mode: viewName === 'history' ? 1 : viewName === 'shadow' ? 2 : 0,
        cells: W.nd_cells(h),
      };
      const diag = Math.hypot(...world.ext);
      cam.dist = clamp(diag * 1.35, 12, 4000);
      cam.target = [0, 0, 0];
      if (d === 1) { cam.yaw = 0; cam.pitch = 0.12; }
      uploadLines(boxEdges(world.ext));
      if (!setRuleIn(currentRule())) setRuleIn(defaultRule());
      reseed();
      resetParticles(false);
    }

    function buildHyper() {
      freeWorld();
      const t0 = performance.now();
      const h = W.hy_new(state.hyCap, randomSeed());
      W.hy_faces_only(h, state.hyFaces ? 1 : 0);
      const N = W.hy_cells(h);
      const rows = Math.ceil((N * 4) / 1024);
      const data = new Float32Array(rows * 1024 * 4);
      data.set(new Float32Array(mem(), W.hy_mats_ptr(h), N * 16));
      gl.bindTexture(gl.TEXTURE_2D, matTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1024, rows, 0, gl.RGBA, gl.FLOAT, data);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      // Cell centres (4th matrix column) for picking.
      const centres = new Float64Array(N * 4);
      for (let i = 0; i < N; i++) for (let r = 0; r < 4; r++) centres[i * 4 + r] = data[i * 16 + 12 + r];
      world = { kind: 'hy', h, N, centres, V: L.I(), driftA: Math.random() * 6.28, cells: W.hy_interior(h), buildMs: performance.now() - t0 };
      cam.dist = BALL_R * 2.9;
      cam.target = [0, 0, 0];
      uploadLines(ballCircles(BALL_R));
      if (!setRuleIn(currentRule())) setRuleIn(defaultRule());
      reseed();
      resetParticles(false);
    }

    function rebuild() {
      if (isHyper()) buildHyper(); else buildNd();
      syncUI();
      persist();
    }

    // ======================================================== simulation control
    function reseed() {
      // A shell over the shown axes says little once most axes are hidden: seed soup there.
      const shape = world.kind === 'nd' && world.d >= 4 && state.shape === 2 ? 1 : state.shape;
      if (world.kind === 'nd') W.nd_randomize(world.h, state.density, shape, randomSeed());
      else W.hy_randomize(world.h, state.density, state.shape === 0 ? 3.2 : 99, randomSeed());
      sinceStep = 0; shiftAnim = 0; dirty = true;
      life.stale = 0;
    }
    function clearAll() {
      if (world.kind === 'nd') W.nd_clear(world.h); else W.hy_clear(world.h);
      sinceStep = 0; shiftAnim = 0; dirty = true;
    }
    function doStep() {
      const t0 = performance.now();
      if (state.foam) foam();
      if (world.kind === 'nd') W.nd_step(world.h); else W.hy_step(world.h);
      const ms = performance.now() - t0;
      stepMs = stepMs ? stepMs * 0.85 + ms * 0.15 : ms;
      dirty = true;
      shiftAnim = 1;
      return ms;
    }
    function manualStep() { doStep(); sinceStep = 0; }
    function togglePlay() { state.running = !state.running; $('btn-play').textContent = state.running ? 'Pause' : 'Play'; }
    const alive = () => (world.kind === 'nd' ? W.nd_alive(world.h) : W.hy_alive(world.h));
    const generation = () => (world.kind === 'nd' ? W.nd_generation(world.h) : W.hy_generation(world.h));

    // Foam: rare single-cell sparks every step. Life support: reseed patches when life dies out or freezes.
    function foam() {
      const k = world.cells * 0.00012;
      const count = Math.floor(k) + (Math.random() < k % 1 ? 1 : 0);
      if (!count) return;
      if (world.kind === 'nd') W.nd_sparks(world.h, count); else W.hy_sparks(world.h, count);
    }
    function blob(r, fill) {
      if (world.kind === 'nd') {
        W.nd_random_coord(world.h);
        W.nd_paint_coord(world.h, r, 1, world.d > 3 ? 1 : 0, fill);
      } else {
        W.hy_paint(world.h, W.hy_random_cell(world.h), Math.max(1, r - 1), 1, fill);
      }
      dirty = true;
    }
    const life = { t: 0, last: -1, stale: 0 };
    function lifeSupport(dt) {
      life.t += dt;
      if (life.t < 1.5) return;
      life.t = 0;
      const p = alive();
      life.stale = Math.abs(p - life.last) <= Math.max(2, p * 0.0005) ? life.stale + 1 : 0;
      life.last = p;
      if (p < world.cells * 0.002) {   // (nearly) extinct: start over
        reseed();
      } else if (p < world.cells * 0.01 || life.stale >= 3) {
        const blobs = Math.min(12, Math.ceil(world.cells / 25000) + 1);
        for (let i = 0; i < blobs; i++) blob(2 + Math.floor(Math.random() * 3), 0.45);
        life.stale = 0;
      }
    }

    function clearRuleError() {
      $('rule-err').textContent = '';
      $('rule-text').classList.remove('bad');
    }
    function applyRuleText(text, remember) {
      if (!setRuleIn(text)) {
        $('rule-err').textContent = 'Use B…/S…, e.g. B6/S567, B10,11/S12-14 or B.25-.39/S.25-.45';
        $('rule-text').classList.add('bad');
        return false;
      }
      clearRuleError();
      if (remember) { state.rules[ruleKey()] = text.trim(); persist(); }
      return true;
    }

    function surprise() {
      const key = ruleKey();
      const ps = presetsFor(key);
      const text = ps.length && Math.random() < 0.6 ? ps[Math.floor(Math.random() * ps.length)][0] : randomRuleText(neighbourCount());
      state.rules[key] = text;
      applyRuleText(text, true);
      state.shape = Math.floor(Math.random() * 3);
      state.density = 0.18 + Math.random() * 0.22;
      const colors = ['flow', 'flow', 'speed', 'flowmap', 'age', 'neon'];
      if (world.kind === 'nd' && world.d > 3) colors.push('w', 'w');
      state.color = colors[Math.floor(Math.random() * colors.length)];
      state.running = true;
      reseed();
      syncUI();
      persist();
    }

    function setDraw(on) {
      state.draw = on;
      document.body.classList.toggle('draw', on);
      syncUI();
    }

    // ======================================================== N-D geometry helpers (JS mirror of the shader)
    function digitsPos(c, P, n) {
      let u = Math.floor(c), s = 0;
      for (let l = 0; l < 4; l++) { s += (u % n) * P[l]; u = Math.floor(u / n); }
      return s;
    }
    function voxelWorld(x, y, z) {
      const w = world;
      const p = w.unfold ? [digitsPos(x, w.P[0], w.n), digitsPos(y, w.P[1], w.n), digitsPos(z, w.P[2], w.n)] : [x, y, z];
      return [p[0] + 0.5 - w.ext[0] / 2, p[1] + 0.5 - w.ext[1] / 2, p[2] + 0.5 - w.ext[2] / 2];
    }
    // World coordinate along an axis of the unfolded layout -> display coordinate, or -1 in a gap.
    function unfoldInv(v, P, n) {
      let r = v;
      let c = 0;
      for (let l = 3; l >= 0; l--) {
        if (P[l] === 0) continue;   // fewer than four levels on this axis
        const d = Math.floor(r / P[l]);
        if (d < 0 || d >= n) return -1;
        r -= d * P[l];
        if (l > 0 && r >= n * P[l - 1] + 1e-6) return -1;
        c = c * n + d;
      }
      return c;
    }

    // ======================================================== picking
    function camBasis() {
      if (world && world.kind === 'hy' && state.hyView === 'inside') {
        const cp = Math.cos(fly.pitch);
        const fwd = [Math.sin(fly.yaw) * cp, Math.sin(fly.pitch), -Math.cos(fly.yaw) * cp];
        const right = norm(cross(fwd, [0, 1, 0]));
        return { eye: [0, 0, 0], fwd, right, up: cross(right, fwd), target: fwd };
      }
      const cp = Math.cos(cam.pitch);
      const eye = [
        cam.target[0] + cam.dist * cp * Math.sin(cam.yaw),
        cam.target[1] + cam.dist * Math.sin(cam.pitch),
        cam.target[2] + cam.dist * cp * Math.cos(cam.yaw),
      ];
      const fwd = norm(sub(cam.target, eye));
      const right = norm(cross(fwd, [0, 1, 0]));
      return { eye, fwd, right, up: cross(right, fwd), target: cam.target };
    }
    function rayAt(x, y) {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      const B = camBasis();
      const tanH = Math.tan(FOVY / 2);
      const nx = ((2 * x) / w - 1) * (w / h) * tanH;
      const ny = (1 - (2 * y) / h) * tanH;
      const d = norm([0, 1, 2].map((a) => B.fwd[a] + B.right[a] * nx + B.up[a] * ny));
      return { o: B.eye, d };
    }

    function pickNd(ray) {
      const w = world;
      if (!w.unfold) {
        const g = [0, 1, 2].map((a) => ray.o[a] + w.ext[a] / 2);
        W.nd_pick(w.h, g[0], g[1], g[2], ray.d[0], ray.d[1], ray.d[2]);
        return { place: W.nd_pick_place(w.h), hit: W.nd_pick_hit(w.h) };
      }
      // Unfolded: march the ray through the box, skipping the gaps between blocks.
      const vol = new Uint8Array(mem(), W.nd_vol_ptr(w.h), w.dims[0] * w.dims[1] * w.dims[2]);
      let t0 = 0, t1 = Infinity;
      for (let a = 0; a < 3; a++) {
        const lo = -w.ext[a] / 2, hi = w.ext[a] / 2;
        if (Math.abs(ray.d[a]) < 1e-9) { if (ray.o[a] < lo || ray.o[a] > hi) return NO_HOVER; continue; }
        let ta = (lo - ray.o[a]) / ray.d[a], tb = (hi - ray.o[a]) / ray.d[a];
        if (ta > tb) [ta, tb] = [tb, ta];
        t0 = Math.max(t0, ta); t1 = Math.min(t1, tb);
      }
      if (t0 > t1) return NO_HOVER;
      let place = -1;
      for (let t = t0; t <= t1; t += 0.2) {
        const x = unfoldInv(ray.o[0] + ray.d[0] * t + w.ext[0] / 2, w.P[0], w.n);
        if (x < 0) continue;
        const y = unfoldInv(ray.o[1] + ray.d[1] * t + w.ext[1] / 2, w.P[1], w.n);
        if (y < 0) continue;
        const z = unfoldInv(ray.o[2] + ray.d[2] * t + w.ext[2] / 2, w.P[2], w.n);
        if (z < 0) continue;
        const lin = x + w.dims[0] * (y + w.dims[1] * z);
        if (vol[lin]) return { place, hit: lin };
        place = lin;
      }
      return { place, hit: -1 };
    }

    // H³: test every cell's displayed position against the ray.
    function hyCellScreen() {
      const w = world;
      const V = w.V;
      const model = state.hyView === 'ball' ? 0 : 1;
      const N = w.N;
      if (!w.ball || w.ball.length !== N * 4) w.ball = new Float32Array(N * 4);
      const out = w.ball;
      const c = w.centres;
      for (let i = 0; i < N; i++) {
        const x = c[i * 4], y = c[i * 4 + 1], z = c[i * 4 + 2], t = c[i * 4 + 3];
        const qx = V[0] * x + V[1] * y + V[2] * z + V[3] * t;
        const qy = V[4] * x + V[5] * y + V[6] * z + V[7] * t;
        const qz = V[8] * x + V[9] * y + V[10] * z + V[11] * t;
        const qt = V[12] * x + V[13] * y + V[14] * z + V[15] * t;
        const k = (model === 0 ? 1 / (1 + qt) : 1 / qt) * BALL_R;
        out[i * 4] = qx * k; out[i * 4 + 1] = qy * k; out[i * 4 + 2] = qz * k;
        const rho2 = Math.min(0.999, (qx * qx + qy * qy + qz * qz) * k * k / (BALL_R * BALL_R));
        out[i * 4 + 3] = BALL_R * HY_D * (model === 0 ? (1 - rho2) / 2 * 2 : Math.pow(1 - rho2, 0.75));
      }
      return out;
    }
    function pickHy(ray) {
      const w = world;
      const b = hyCellScreen();
      const voids = new Uint8Array(mem(), W.hy_void_ptr(w.h), w.N);
      const cur = new Uint8Array(mem(), W.hy_cur_ptr(w.h), w.N);
      const inside = state.hyView === 'inside';
      let hit = -1, hitT = Infinity, place = -1, placeScore = Infinity;
      for (let i = 0; i < w.N; i++) {
        if (voids[i] || (inside && i === 0)) continue;
        const px = b[i * 4] - ray.o[0], py = b[i * 4 + 1] - ray.o[1], pz = b[i * 4 + 2] - ray.o[2];
        const t = px * ray.d[0] + py * ray.d[1] + pz * ray.d[2];
        if (t <= 0) continue;
        const ex = px - t * ray.d[0], ey = py - t * ray.d[1], ez = pz - t * ray.d[2];
        const r = b[i * 4 + 3];
        if (ex * ex + ey * ey + ez * ez > r * r) continue;
        if (cur[i] && t < hitT) { hitT = t; hit = i; }
        const score = inside ? t : Math.hypot(b[i * 4], b[i * 4 + 1], b[i * 4 + 2]);
        if (score < placeScore) { placeScore = score; place = i; }
      }
      return { place: hit >= 0 ? hit : place, hit };
    }
    const pickAt = (x, y) => (world.kind === 'nd' ? pickNd(rayAt(x, y)) : pickHy(rayAt(x, y)));

    function paint(p, on) {
      const w = world;
      if (w.kind === 'nd') {
        const lin = on ? p.place : p.hit;
        if (lin < 0) return;
        const allHidden = w.viewName === 'shadow' ? 1 : 0;
        W.nd_paint(w.h, lin, state.brush, on ? 1 : 0, allHidden, on && allHidden ? 0.5 : 1);
      } else {
        const cell = on ? p.place : p.hit;
        if (cell < 0) return;
        W.hy_paint(w.h, cell, Math.max(0, state.brush - 1), on ? 1 : 0, on ? 0.6 : 1);
      }
      dirty = true;
      sinceStep = 0; shiftAnim = 0;
      ptr.painted = true;
    }

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
      const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    }

    // ======================================================== hyperbolic view
    const hyInside = () => world.kind === 'hy' && state.hyView === 'inside';
    function hyMove(dir, eta) {   // move the viewer by eta along view-space unit dir
      world.V = L.mul(L.boost(dir, -eta), world.V);
    }
    function updateHyperView(dt) {
      const w = world;
      if (hyInside()) {
        const B = camBasis();
        const sp = 0.9 * dt;
        const mv = (v, s) => hyMove(norm(v), s);
        if (keys.has('KeyW')) mv(B.fwd, sp);
        if (keys.has('KeyS')) mv(B.fwd, -sp);
        if (keys.has('KeyD')) mv(B.right, sp);
        if (keys.has('KeyA')) mv(B.right, -sp);
        if (keys.has('KeyE')) mv([0, 1, 0], sp);
        if (keys.has('KeyQ')) mv([0, 1, 0], -sp);
        if (state.orbit && !ptr.down) mv(B.fwd, dt * 0.12);
      } else if (state.orbit && !ptr.down) {
        w.driftA += dt * 0.05;
        const a = w.driftA;
        hyMove([Math.cos(a), Math.sin(a * 0.7) * 0.4, Math.sin(a)], dt * 0.07);
      }
      L.fix(w.V);
      // Re-anchor when the view centre has wandered into another cell, so we never run off the edge.
      const V = w.V;
      const p = [-V[12], -V[13], -V[14], V[15]];
      if (p[3] > Math.cosh(0.62)) {
        const k = W.hy_nearest(w.h, p[0], p[1], p[2], p[3]);
        if (k !== 0) {
          W.hy_recenter(w.h, k);
          const Mk = new Float64Array(mem(), W.hy_mat64_ptr(w.h, k), 16).slice();
          w.V = L.fix(L.mul(w.V, Mk));
          dirty = true;
        }
      }
    }

    // ======================================================== particles: flow trails and boids
    const PT = { n: 0, x: null, y: null, z: null, vx: null, vy: null, vz: null, life: null, age: null, px: null, py: null, pz: null, pa: null, seg: null, head: 0, K: 0, ok: false };
    const BOID = { R: 2.6, Rs: 0.9, kF: 0.3, kA: 0.14, kC: 0.02, kS: 0.07, cruise: 0.26, vmin: 0.1, vmax: 0.9, maxNb: 10, maxScan: 48 };
    const trailMult = () => 0.25 * Math.pow(64, state.trailN);
    const trailsPossible = () => world && world.kind === 'nd' && world.flowScale > 0;
    function fieldVel() {
      const w = world;
      const n = w.fdims[0] * w.fdims[1] * w.fdims[2];
      return [0, 1, 2].map((a) => new Float32Array(mem(), W.nd_vel_ptr(w.h, a), n));
    }
    function resetParticles(keep) {
      PT.ok = trailsPossible();
      if (!PT.ok) { PT.n = 0; return; }
      const w = world;
      const fl = w.fdims[0] * w.fdims[1] * w.fdims[2];
      const base = clamp(Math.round(fl * 0.05), 300, 2500);
      const n = clamp(Math.round(base * trailMult()), 40, 40000);
      const K = Math.round(state.trailLen);
      const old = keep && PT.n ? { ...PT } : null;
      PT.n = n; PT.K = K; PT.head = 0;
      for (const k of ['x', 'y', 'z', 'vx', 'vy', 'vz', 'life', 'age']) PT[k] = new Float32Array(n);
      for (const k of ['px', 'py', 'pz', 'pa']) PT[k] = new Float32Array(n);   // where the last segment ended
      PT.seg = new Float32Array(n * 10);
      gl.bindBuffer(gl.ARRAY_BUFFER, trailB.buf);
      gl.bufferData(gl.ARRAY_BUFFER, n * K * 40, gl.DYNAMIC_DRAW);   // zeros: nothing drawn yet
      const m = old ? Math.min(old.n, n) : 0;
      for (const k of ['x', 'y', 'z', 'vx', 'vy', 'vz', 'life', 'age']) if (m) PT[k].set(old[k].subarray(0, m));
      for (let k = m; k < n; k++) { spawn(k, null); PT.age[k] = -Math.random() * 2; }
    }
    function fieldIndex(x, y, z) {   // positions are f32, so one just below the side can round up to it
      const f = world.fdims;
      return Math.min(Math.floor(x), f[0] - 1) + f[0] * (Math.min(Math.floor(y), f[1] - 1) + f[1] * Math.min(Math.floor(z), f[2] - 1));
    }
    function spawn(k, vel) {
      const f = world.fdims;
      let x = 0, y = 0, z = 0;
      for (let t = 0; t < 8; t++) {
        x = Math.random() * f[0]; y = Math.random() * f[1]; z = Math.random() * f[2];
        if (!vel) break;
        const i = fieldIndex(x, y, z);
        if (vel[0][i] ** 2 + vel[1][i] ** 2 + vel[2][i] ** 2 > 0.06 ** 2) break;
      }
      PT.x[k] = x; PT.y[k] = y; PT.z[k] = z;
      PT.life[k] = 1.2 + Math.random() * 3 + (state.boids ? 6 + Math.random() * 10 : 0);
      PT.age[k] = 0;
      const a = Math.random() * 6.283, b = Math.acos(2 * Math.random() - 1);
      const i = vel ? fieldIndex(x, y, z) : -1;
      PT.vx[k] = (i >= 0 ? vel[0][i] : 0) + Math.sin(b) * Math.cos(a) * BOID.cruise;
      PT.vy[k] = (i >= 0 ? vel[1][i] : 0) + (f[1] > 1 ? Math.cos(b) * BOID.cruise : 0);
      PT.vz[k] = (i >= 0 ? vel[2][i] : 0) + (f[2] > 1 ? Math.sin(b) * Math.sin(a) * BOID.cruise : 0);
    }
    // Unfolded: continuous position inside a block, the integer part through the layout and the fraction added.
    function blockPos(d, a) {
      const w = world;
      const c = Math.floor(d + 0.5);
      return digitsPos(clamp(c, 0, w.dims[a] - 1), w.P[a], w.n) + d - c + 0.5 - w.ext[a] / 2;
    }
    function particleWorld(x, y, z, out, o) {
      const w = world;
      const s = w.flowScale;
      const dx = x * s - 0.5, dz = z * s - 0.5;
      const dy = w.viewName === 'history' ? w.dims[1] - 1 + 0.35 : y * s - 0.5;
      if (w.unfold) {
        out[o] = blockPos(dx, 0); out[o + 1] = blockPos(dy, 1); out[o + 2] = blockPos(dz, 2);
        return;
      }
      out[o] = dx + 0.5 - w.ext[0] / 2;
      out[o + 1] = dy + 0.5 - w.ext[1] / 2;
      out[o + 2] = dz + 0.5 - w.ext[2] / 2;
    }
    // Boids in 3D: steer by the flow under each particle plus alignment, cohesion and separation.
    let bHead = new Int32Array(1), bNext = new Int32Array(1);
    function flock(dtg, vel) {
      if (dtg <= 0) return;
      const f = world.fdims, n = PT.n, R2 = BOID.R ** 2, Rs2 = BOID.Rs ** 2;
      const g = f.map((v) => Math.max(1, Math.floor(v / BOID.R)));
      const bs = f.map((v, a) => v / g[a]);
      const cells = g[0] * g[1] * g[2];
      if (bHead.length < cells) bHead = new Int32Array(cells);
      if (bNext.length < n) bNext = new Int32Array(n);
      bHead.fill(-1, 0, cells);
      const bi = (v, a) => clamp(Math.floor(v / bs[a]), 0, g[a] - 1);
      for (let k = 0; k < n; k++) {
        const b = bi(PT.x[k], 0) + g[0] * (bi(PT.y[k], 1) + g[1] * bi(PT.z[k], 2));
        bNext[k] = bHead[b]; bHead[b] = k;
      }
      const wrap = (d, Lf) => d - Lf * Math.round(d / Lf);
      const h = Math.min(dtg, 1);
      for (let k = 0; k < n; k++) {
        const x = PT.x[k], y = PT.y[k], z = PT.z[k];
        const c0 = bi(x, 0), c1 = bi(y, 1), c2 = bi(z, 2);
        let cnt = 0, ax = 0, ay = 0, az = 0, cx = 0, cy = 0, cz = 0, sx = 0, sy = 0, sz = 0, scan = 0;
        search: for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const gx = (c0 + dx + g[0]) % g[0], gy = (c1 + dy + g[1]) % g[1], gz = (c2 + dz + g[2]) % g[2];
          for (let j = bHead[gx + g[0] * (gy + g[1] * gz)]; j >= 0; j = bNext[j]) {
            if (j === k) continue;
            if (++scan > BOID.maxScan) break search;
            const ddx = wrap(PT.x[j] - x, f[0]), ddy = wrap(PT.y[j] - y, f[1]), ddz = wrap(PT.z[j] - z, f[2]);
            const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (d2 > R2 || d2 < 1e-8) continue;
            cnt++; ax += PT.vx[j]; ay += PT.vy[j]; az += PT.vz[j]; cx += ddx; cy += ddy; cz += ddz;
            if (d2 < Rs2) { sx -= ddx / d2; sy -= ddy / d2; sz -= ddz / d2; }
            if (cnt >= BOID.maxNb) break search;
          }
        }
        const i = fieldIndex(x, y, z);
        const fx = vel[0][i], fy = vel[1][i], fz = vel[2][i];
        let gx = fx * BOID.kF + sx * BOID.kS + (Math.random() - 0.5) * 0.05;
        let gy = fy * BOID.kF + sy * BOID.kS + (Math.random() - 0.5) * 0.05;
        let gz = fz * BOID.kF + sz * BOID.kS + (Math.random() - 0.5) * 0.05;
        if (cnt) {
          gx += (ax / cnt - PT.vx[k]) * BOID.kA + (cx / cnt) * BOID.kC;
          gy += (ay / cnt - PT.vy[k]) * BOID.kA + (cy / cnt) * BOID.kC;
          gz += (az / cnt - PT.vz[k]) * BOID.kA + (cz / cnt) * BOID.kC;
        }
        let vx = PT.vx[k] + gx * h, vy = PT.vy[k] + gy * h, vz = PT.vz[k] + gz * h;
        if (f[1] === 1) vy = 0;
        if (f[2] === 1) vz = 0;
        const sp = Math.sqrt(vx * vx + vy * vy + vz * vz) || 1e-6, target = BOID.cruise + Math.sqrt(fx * fx + fy * fy + fz * fz) * 0.6;
        const ns = clamp(sp + (target - sp) * Math.min(1, 0.15 * h), BOID.vmin, BOID.vmax);
        PT.vx[k] = (vx / sp) * ns; PT.vy[k] = (vy / sp) * ns; PT.vz[k] = (vz / sp) * ns;
      }
    }
    function updateParticles(dt) {
      if (!PT.ok || !PT.n) return 0;
      const w = world;
      const vel = fieldVel();
      const gps = state.running ? state.speed : 0;
      const f = w.fdims;
      const per = w.unfold ? Math.max(1, Math.round(w.n / w.flowScale)) : 0;
      if (state.boids) flock(gps * dt, vel);
      const K = PT.K;
      PT.head = (PT.head + 1) % K;
      const pos = [PT.x, PT.y, PT.z], from = state.boids ? [PT.vx, PT.vy, PT.vz] : null;
      const { px, py, pz, pa, age, life: left, seg: S } = PT;
      const at = [0, 0, 0];
      const sc = gps * dt;
      for (let k = 0; k < PT.n; k++) {
        const i = fieldIndex(PT.x[k], PT.y[k], PT.z[k]);
        const o = k * 10;
        let jump = false, sp2 = 0;
        for (let a = 0; a < 3; a++) {
          const flow = vel[a][i], v = from ? from[a][k] : flow;
          sp2 += flow * flow;
          S[o + 6 + a] = v;
          if (f[a] === 1) { pos[a][k] = 0; continue; }
          const len = per || f[a];   // unfolded: wrap inside the block
          const b = per ? Math.floor(pos[a][k] / per) * per : 0;
          let l = pos[a][k] + v * sc - b;
          if (l < 0 || l >= len) { l = ((l % len) + len) % len; jump = true; }
          pos[a][k] = b + l;
        }
        age[k] += dt;
        left[k] -= dt * (state.boids ? 1 : sp2 < 0.04 ** 2 ? 3 : 1);
        if (left[k] <= 0) { spawn(k, vel); jump = true; }
        // One new segment per particle, from where the last one ended.
        const alpha = jump || age[k] < 0 ? 0 : Math.min(1, age[k] / 0.4, left[k] / 0.6);
        particleWorld(PT.x[k], PT.y[k], PT.z[k], at, 0);
        S[o] = px[k]; S[o + 1] = py[k]; S[o + 2] = pz[k];
        S[o + 3] = px[k] = at[0]; S[o + 4] = py[k] = at[1]; S[o + 5] = pz[k] = at[2];
        S[o + 9] = Math.max(0, Math.min(alpha, pa[k]));
        pa[k] = alpha;
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, trailB.buf);
      gl.bufferSubData(gl.ARRAY_BUFFER, PT.head * PT.n * 40, S);
      return PT.n * K;
    }

    // ======================================================== sound: births play a pentatonic scale
    // Low cells play low notes (in a history stack, left to right). A band of the grid sounds when more
    // is born in it than usual, so a steady world falls silent and a changing one makes a tune.
    const SCALE = Array.from({ length: 15 }, (_, i) => 110 * Math.pow(2, Math.floor(i / 5) + [0, 3, 5, 7, 10][i % 5] / 12));
    const BEAT = 0.18;          // seconds between notes, whatever the speed
    const SND = { ctx: null, out: null, next: 0, born: new Float32Array(15), pan: new Float32Array(15), usual: new Float32Array(15), world: null };
    function setSound(on) {
      state.sound = on;
      if (on && !SND.ctx) {
        const ctx = SND.ctx = new AudioContext();
        SND.out = ctx.createGain();
        SND.out.gain.value = 0.5;
        const echo = ctx.createDelay(1), back = ctx.createGain(), soft = ctx.createDynamicsCompressor();
        echo.delayTime.value = BEAT * 2; back.gain.value = 0.35;
        SND.out.connect(soft); SND.out.connect(echo);
        echo.connect(back); back.connect(echo); back.connect(soft);
        soft.connect(ctx.destination);
      }
      if (SND.ctx) { if (on) SND.ctx.resume(); else SND.ctx.suspend(); }
      SND.world = null;
      syncUI();
    }
    function note(freq, gain, pan) {
      const ctx = SND.ctx, t = ctx.currentTime;
      const env = ctx.createGain(), side = ctx.createStereoPanner();
      side.pan.value = clamp(pan, -0.9, 0.9);
      env.gain.setValueAtTime(0, t);
      env.gain.linearRampToValueAtTime(gain, t + 0.008);
      env.gain.exponentialRampToValueAtTime(0.0001, t + 1.1);
      env.connect(side); side.connect(SND.out);
      for (const [mult, type] of [[1, 'sine'], [2, 'triangle']]) {
        const o = ctx.createOscillator(), g = ctx.createGain();
        o.type = type; o.frequency.value = freq * mult; g.gain.value = mult === 1 ? 1 : 0.18;
        o.connect(g); g.connect(env);
        o.start(t); o.stop(t + 1.15);
      }
    }
    // Reads the draw list that was just uploaded.
    function sing(B) {
      const w = world, { born, pan, usual } = SND;
      const fresh = SND.world !== w;
      if (fresh) { born.fill(0); pan.fill(0); usual.fill(0); SND.world = w; SND.next = 0; }
      const nd = w.kind === 'nd', history = w.mode === 1, shadow = w.mode === 2;
      const list = u32(nd ? W.nd_inst_ptr(w.h) : W.hy_inst_ptr(w.h), 2 * counts.live);
      const hop = Math.ceil(counts.live / 6000) || 1;
      for (let i = 0; i < counts.live; i += hop) {
        const lin = list[2 * i] & 0x3FFFFF, level = (list[2 * i] >>> 22) & 127;
        if (!shadow && level !== 1) continue;   // level 1: just born
        const weight = shadow ? level : 1;      // in the shadow the level is how full a column is: hear it fill up
        let x, y, z;   // -1..1
        if (nd) {
          const X = w.dims[0], Y = w.dims[1];
          x = (2 * (lin % X) + 1) / X - 1; y = (2 * (Math.floor(lin / X) % Y) + 1) / Y - 1; z = (2 * Math.floor(lin / (X * Y)) + 1) / w.dims[2] - 1;
          if (history) { if (y < 1 - 1.5 / Y) continue; y = x; }
        } else {
          const c = w.centres, V = w.V, j = lin * 4;
          const row = (a) => V[a] * c[j] + V[a + 1] * c[j + 1] + V[a + 2] * c[j + 2] + V[a + 3] * c[j + 3];
          const q = 1 + row(12);
          x = row(0) / q; y = row(4) / q; z = row(8) / q;
        }
        const b = clamp(Math.floor((y + 1) * 7.5), 0, 14);
        born[b] += weight; pan[b] += weight * (x * B.right[0] + z * B.right[2]);
      }
      const t = SND.ctx.currentTime;
      if (t < SND.next) return;
      SND.next = t + BEAT;
      const loud = SCALE.map((_, b) => (born[b] - usual[b]) / (Math.sqrt(usual[b]) + 2));
      for (let voice = 0; voice < 3 && !fresh; voice++) {
        const b = loud.indexOf(Math.max(...loud));
        if (loud[b] < 0.8) break;
        note(SCALE[b], 0.1 + 0.2 * Math.min(1, loud[b] / 5), pan[b] / born[b]);
        loud[b] = 0;
      }
      for (let b = 0; b < 15; b++) usual[b] += (born[b] - usual[b]) * (fresh ? 1 : 0.25);
      born.fill(0); pan.fill(0);
    }

    // ======================================================== input
    function releasePointer() { ptr.down = false; ptr.button = -1; ptr.orbiting = false; ptr.panning = false; }
    canvas.addEventListener('pointerdown', (e) => {
      canvas.setPointerCapture(e.pointerId);
      ptr.down = true; ptr.button = e.button; ptr.moved = false;
      ptr.painted = false;
      ptr.x = ptr.sx = ptr.lx = e.clientX; ptr.y = ptr.sy = ptr.ly = e.clientY; ptr.inside = true;   // a touch has no move before it
      ptr.orbiting = e.button === 1 || (e.button === 0 && (!state.draw || e.altKey || e.shiftKey));
      ptr.panning = e.button === 2 && !state.draw && !hyInside();
    });
    canvas.addEventListener('pointermove', (e) => {
      ptr.x = e.clientX; ptr.y = e.clientY; ptr.inside = true;
      if (!ptr.down) return;
      const dx = e.clientX - ptr.lx, dy = e.clientY - ptr.ly;
      ptr.lx = e.clientX; ptr.ly = e.clientY;
      if (Math.hypot(e.clientX - ptr.sx, e.clientY - ptr.sy) > 4) ptr.moved = true;
      if (ptr.orbiting) {
        if (hyInside()) {
          fly.yaw += dx * 0.004;
          fly.pitch = clamp(fly.pitch - dy * 0.004, -1.5, 1.5);
        } else {
          cam.yaw -= dx * 0.006;
          cam.pitch = clamp(cam.pitch + dy * 0.005, -1.45, 1.45);
        }
      } else if (ptr.panning) {
        if (world.kind === 'hy') {   // drag the hyperbolic space itself
          const B = camBasis();
          const k = 0.004;
          const v = [0, 1, 2].map((a) => -B.right[a] * dx * k + B.up[a] * dy * k);
          const l = Math.hypot(...v);
          if (l > 0) hyMove(norm(v), -l);
        } else {
          const k = cam.dist * 0.0015;
          const B = camBasis();
          for (let a = 0; a < 3; a++) cam.target[a] += -B.right[a] * dx * k + B.up[a] * dy * k;
        }
      }
    });
    canvas.addEventListener('pointerup', (e) => {
      if (ptr.down && !ptr.moved && (state.draw ? !ptr.orbiting && !ptr.painted : true)) {   // drawing: a tap shorter than a frame
        const p = pickAt(e.clientX, e.clientY);
        if (ptr.button === 0) paint(p, true);
        if (ptr.button === 2) paint(p, false);
      }
      releasePointer();
      try { canvas.releasePointerCapture(e.pointerId); } catch (_) { /* already released */ }
    });
    canvas.addEventListener('pointercancel', () => { releasePointer(); ptr.inside = false; });
    canvas.addEventListener('pointerleave', () => { ptr.inside = false; });
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (hyInside()) { hyMove(camBasis().fwd, -e.deltaY * 0.002); return; }
      const ref = world.kind === 'hy' ? BALL_R * 2 : Math.hypot(...world.ext);
      cam.dist = clamp(cam.dist * Math.exp(e.deltaY * 0.0012), ref * 0.05, ref * 5);
    }, { passive: false });

    const SPACE_KEYS = { Digit1: '1', Digit2: '2', Digit3: '3', Digit4: '4', Digit5: '5', Digit6: '6', Digit7: '7', Digit8: '8', Digit9: '9', Digit0: '10', Minus: '11', KeyY: 'h' };
    window.addEventListener('keydown', (e) => {
      const tag = e.target && e.target.tagName;
      if (tag === 'SELECT' || tag === 'TEXTAREA' || e.metaKey || e.ctrlKey) return;
      if (tag === 'INPUT' && (e.target.type !== 'range' || e.code.startsWith('Arrow'))) return;   // a slider only needs its arrows
      if (hyInside() && ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE'].includes(e.code)) { keys.add(e.code); e.preventDefault(); return; }
      if (SPACE_KEYS[e.code]) { setSpace(SPACE_KEYS[e.code]); return; }
      switch (e.code) {
        case 'Space': e.preventDefault(); togglePlay(); break;
        case 'KeyS': case 'ArrowRight': manualStep(); break;
        case 'KeyR': reseed(); break;
        case 'KeyC': clearAll(); break;
        case 'KeyD': setDraw(!state.draw); break;
        case 'KeyA': toggle('orbit'); break;
        case 'KeyH': document.body.classList.toggle('hide-ui'); break;
        case 'KeyK': setColor(cycle(COLORS, state.color)); break;
        case 'KeyV': cycleView(); break;
        case 'KeyN': toggleNeighbourhood(); break;
        case 'KeyT': toggle('trails'); break;
        case 'KeyB': toggle('boids'); break;
        case 'KeyE': toggle('field'); break;
        case 'KeyG': toggle('cells'); break;
        case 'KeyF': toggle('foam'); break;
        case 'KeyL': toggle('support'); break;
        case 'KeyM': setSound(!state.sound); break;
        case 'BracketRight': state.speed = Math.min(60, state.speed + 2); syncUI(); break;
        case 'BracketLeft': state.speed = Math.max(1, state.speed - 2); syncUI(); break;
        default: break;
      }
    });
    window.addEventListener('keyup', (e) => keys.delete(e.code));
    window.addEventListener('blur', () => keys.clear());
    window.addEventListener('resize', resize);

    // ======================================================== UI
    function seg(el, items, isOn, onClick, disabled) {
      el.innerHTML = '';
      for (const [key, label, title] of items) {
        const b = document.createElement('button');
        b.textContent = label;
        if (title) b.title = title;
        b.className = isOn(key) ? 'on' : '';
        b.disabled = !!(disabled && disabled(key));
        b.onclick = () => { onClick(key); };
        el.appendChild(b);
      }
    }
    function cycle(list, cur) { const ks = list.map((e) => e[0]); return ks[(ks.indexOf(cur) + 1) % ks.length]; }
    function setSpace(k) {
      if (k === state.space) return;
      state.space = k;
      rebuild();
    }
    const viewsNow = () => (isHyper() ? VIEWS_HYPER : dimOf() <= 2 ? VIEWS_LOW : dimOf() === 3 ? [] : VIEWS_HIGH);
    function curViewKey() { return isHyper() ? state.hyView : dimOf() <= 2 ? state.lowView : state.ndView; }
    function setView(k) {
      if (isHyper()) {
        state.hyView = k;
        if (k === 'inside') { fly.yaw = -cam.yaw; fly.pitch = -cam.pitch * 0.5; }
        dirty = true;
        syncUI(); persist();
      } else if (dimOf() <= 2) { state.lowView = k; rebuild(); }
      else if (dimOf() > 3) { state.ndView = k; rebuild(); }
    }
    function cycleView() { const v = viewsNow(); if (v.length) setView(cycle(v, curViewKey())); }
    function toggleNeighbourhood() {
      if (isHyper()) {
        state.hyFaces = !state.hyFaces;
        W.hy_faces_only(world.h, state.hyFaces ? 1 : 0);
      } else {
        state.vonNeumann[state.space] = !isVN();
        W.nd_set_von_neumann(world.h, isVN() ? 1 : 0);
      }
      if (!applyRuleText(currentRule(), false)) applyRuleText(defaultRule(), false);
      reseed();
      syncUI(); persist();
    }
    function setColor(k) { state.color = k; syncUI(); persist(); }
    function toggle(k) {
      state[k] = !state[k];
      if (k === 'boids' && state.boids && PT.ok) for (let j = 0; j < PT.n; j++) PT.life[j] += 4 + Math.random() * 8;
      syncUI(); persist();
    }

    function syncUI() {
      const d = dimOf();
      seg($('seg-space'), SPACES.map(([k, l]) => [k, l, k === 'h' ? 'Hyperbolic space: the order-5 cubic honeycomb {4,3,5}' : `${k}-dimensional torus`]),
        (k) => k === state.space, setSpace);
      $('space-note').textContent = isHyper() ? 'hyperbolic · {4,3,5}' : `${d}D torus · ${sideOf(d)}${d > 1 ? '^' + d : ''} = ${fmt(sideOf(d) ** d)}`;
      const views = viewsNow();
      seg($('seg-view'), views, (k) => k === curViewKey(), setView);
      $('seg-view').style.display = views.length ? '' : 'none';
      $('view-note').textContent = isHyper()
        ? (state.hyView === 'inside' ? 'WASD QE fly · drag look' : 'right-drag moves space')
        : d === 3 ? 'the grid itself' : d <= 2 ? 'time goes up' : { shadow: 'hidden axes summed', slice: 'one 3D section', unfold: 'all blocks' }[state.ndView];
      // Hidden-axis sliders for the slice view.
      const sl = $('slices');
      sl.innerHTML = '';
      if (world && world.kind === 'nd' && world.viewName === 'slice') {
        for (let a = 3; a < world.d; a++) {
          const lab = document.createElement('label');
          lab.className = 'ctl';
          lab.innerHTML = `<span class="lbl"><span>axis ${a + 1}</span><span><b>${world.slice[a]}</b> / ${world.n - 1}</span></span>`;
          const inp = document.createElement('input');
          inp.type = 'range'; inp.min = '0'; inp.max = String(world.n - 1); inp.value = String(world.slice[a]);
          inp.addEventListener('input', () => {
            world.slice[a] = Number(inp.value);
            lab.querySelector('b').textContent = inp.value;
            W.nd_set_slice(world.h, a, world.slice[a]);
            dirty = true; shiftAnim = 0;
          });
          lab.appendChild(inp);
          sl.appendChild(lab);
        }
      }
      const vn = isVN();
      seg($('seg-nbhd'), isHyper()
        ? [['all', 'touching (110)'], ['faces', 'faces (6)']]
        : [['m', `Moore (${fmt(3 ** d - 1)})`], ['v', `von Neumann (${2 * d})`]],
      (k) => (isHyper() ? (k === 'faces') === state.hyFaces : (k === 'v') === vn),
      (k) => { if (isHyper() ? (k === 'faces') !== state.hyFaces : (k === 'v') !== vn) toggleNeighbourhood(); });
      $('nbhd-note').textContent = !isHyper() && d >= 7 && !vn ? 'huge boxes act like mean field' : '';

      // Rules.
      const K = neighbourCount();
      $('rule-k').textContent = `${fmt(K)} neighbours`;
      const sel = $('rule-preset');
      const ps = presetsFor(ruleKey());
      const cur = currentRule();
      sel.innerHTML = ps.map(([r, name], i) => `<option value="${i}">${name} · ${r}</option>`).join('') + '<option value="-1">Custom</option>';
      const idx = ps.findIndex(([r]) => r === cur);
      sel.value = String(idx);
      const ri = $('rule-text');
      if (document.activeElement !== ri && ri.value !== cur) { ri.value = cur; clearRuleError(); }

      seg($('seg-color'), COLORS, (k) => k === state.color, setColor, (k) => k === 'w' && !(world && world.kind === 'nd' && world.d > 3));
      legend();

      // Size.
      const size = $('size');
      if (isHyper()) {
        $('size-label').textContent = 'Region';
        size.innerHTML = HY_CAPS.map(([v, l]) => `<option value="${v}">${l}</option>`).join('');
        size.value = String(state.hyCap);
      } else {
        $('size-label').textContent = 'Side';
        size.innerHTML = SIDES[d].map((v) => `<option value="${v}">${v}${d > 1 ? '^' + d : ''}</option>`).join('');
        size.value = String(sideOf(d));
      }
      $('shape').value = String(state.shape);
      $('density').value = String(Math.round(state.density * 100));
      $('brush').value = String(state.brush);
      $('speed').value = String(state.speed);
      $('v-speed').textContent = String(state.speed);
      $('v-density').textContent = Math.round(state.density * 100) + '%';
      $('v-brush').textContent = String(state.brush);
      $('btn-play').textContent = state.running ? 'Pause' : 'Play';

      const tp = trailsPossible();
      seg($('seg-layers'), [['cells', 'cells'], ['field', 'field'], ['trails', 'trails'], ['boids', 'boids']],
        (k) => state[k], toggle, (k) => (k === 'trails' && !tp) || (k === 'boids' && (!tp || !state.trails)));
      seg($('seg-toggles'), [['foam', 'foam'], ['support', 'life support'], ['orbit', isHyper() ? 'drift' : 'auto-orbit'], ['glow', 'glow'], ['floor', 'floor'], ['draw', 'draw'], ['sound', '♪ sound', 'Births play a pentatonic scale: low cells, low notes (M)']],
        (k) => state[k], (k) => (k === 'draw' ? setDraw(!state.draw) : k === 'sound' ? setSound(!state.sound) : toggle(k)));
      $('trail-ctl').classList.toggle('off', !(state.trails && tp));
      $('trailN').value = String(state.trailN);
      $('v-trailN').textContent = '×' + (+trailMult().toPrecision(2));
      $('trailLen').value = String(state.trailLen);
      $('v-trailLen').textContent = String(state.trailLen);
      $('trailW').value = String(state.trailW);
      $('v-trailW').textContent = state.trailW + 'px';

      $('hint').innerHTML = hyInsideUI()
        ? 'Drag look · <kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd><kbd>Q</kbd><kbd>E</kbd> fly · Wheel forward · Click add · Right-click remove · <kbd>Space</kbd> play <kbd>→</kbd> step <kbd>V</kbd> view <kbd>H</kbd> hide'
        : 'Drag orbit · Right-drag pan · Wheel zoom · Click add · Right-click remove · <kbd>1</kbd>–<kbd>0</kbd> <kbd>-</kbd> dims <kbd>Y</kbd> H³ <kbd>V</kbd> view <kbd>N</kbd> nbhd <kbd>K</kbd> colour <kbd>T</kbd> trails <kbd>B</kbd> boids <kbd>E</kbd> field <kbd>Space</kbd> play <kbd>S</kbd> step <kbd>R</kbd> seed <kbd>C</kbd> clear <kbd>M</kbd> sound <kbd>H</kbd> hide';
    }
    const hyInsideUI = () => isHyper() && state.hyView === 'inside';

    function legend() {
      const lg = $('legend');
      const lt = $('legend-text');
      lg.className = '';
      lg.style.background = '';
      const c = state.color;
      if (c === 'flow') {
        const stops = [];
        for (let k = 0; k <= 24; k++) {
          const t = k / 24;
          // CSS angles run clockwise, the shader's atan() counter-clockwise.
          const rgb = [0, 0.6667, 0.3333].map((o) => Math.round(255 * (0.5 + 0.5 * Math.cos(2 * Math.PI * (o - t)))));
          stops.push(`rgb(${rgb}) ${(t * 360).toFixed(1)}deg`);
        }
        lg.className = 'ring';
        lg.style.background = `conic-gradient(from 90deg, ${stops.join(',')})`;
        lt.textContent = 'hue = direction on screen\nwhite = still';
      } else if (c === 'flowmap') {
        lg.className = 'square';
        lg.style.background = 'linear-gradient(to right, #000, #f00), linear-gradient(to top, #000, #0f0)';
        lg.style.backgroundBlendMode = 'screen';
        lt.textContent = 'R G B = x y z flow\ngrey = still';
      } else if (c === 'speed') {
        lg.className = 'square';
        lg.style.background = 'linear-gradient(to top, #290d5c, #b81f85, #ff731f, #fff29e)';
        lt.textContent = 'bright = fast\ndark = still';
      } else if (c === 'age') {
        lg.className = 'square';
        lg.style.background = 'linear-gradient(to top, #e0a040, #40c0a0, #6040e0, #e04080)';
        lt.textContent = world && world.mode === 2 ? 'colour = how full the\nhidden axes are' : 'colour = age\nwhite = just born';
      } else if (c === 'w') {
        lg.className = 'ring';
        lg.style.background = 'conic-gradient(red, yellow, lime, cyan, blue, magenta, red)';
        lt.textContent = 'hue = position\nalong axis 4';
      } else if (c === 'height' || c === 'neon') {
        lg.className = 'square';
        lg.style.background = c === 'neon' ? 'linear-gradient(to top, #0df2ff, #ff1fbf)' : 'linear-gradient(to top, #68f91e, #1479ef, #e60b90)';
        lt.textContent = 'colour = height';
      } else {
        lg.style.background = 'radial-gradient(circle, #eee 30%, transparent 34%)';
        lt.textContent = 'classic';
      }
    }

    $('btn-play').addEventListener('click', togglePlay);
    $('btn-step').addEventListener('click', manualStep);
    $('btn-random').addEventListener('click', reseed);
    $('btn-clear').addEventListener('click', clearAll);
    $('btn-surprise').addEventListener('click', surprise);
    $('btn-surprise').title = 'Random rule, seed and colours, then play';
    $('speed').addEventListener('input', (e) => { state.speed = Number(e.target.value); $('v-speed').textContent = String(state.speed); persist(); });
    $('density').addEventListener('input', (e) => { state.density = Number(e.target.value) / 100; $('v-density').textContent = e.target.value + '%'; persist(); });
    $('brush').addEventListener('input', (e) => { state.brush = Number(e.target.value); $('v-brush').textContent = e.target.value; persist(); });
    $('shape').addEventListener('change', (e) => { state.shape = Number(e.target.value); persist(); });
    $('size').addEventListener('change', (e) => {
      if (isHyper()) state.hyCap = Number(e.target.value); else state.sides[dimOf()] = Number(e.target.value);
      rebuild();
    });
    $('rule-preset').addEventListener('change', (e) => {
      const i = Number(e.target.value);
      const ps = presetsFor(ruleKey());
      if (i >= 0 && ps[i]) { applyRuleText(ps[i][0], true); syncUI(); }
    });
    $('rule-text').addEventListener('change', (e) => { if (applyRuleText(e.target.value, true)) syncUI(); });
    $('rule-text').addEventListener('keydown', (e) => { e.stopPropagation(); if (e.key === 'Enter') e.target.blur(); });
    $('btn-rule-random').addEventListener('click', () => { applyRuleText(randomRuleText(neighbourCount()), true); syncUI(); });
    $('trailN').addEventListener('input', (e) => { state.trailN = Number(e.target.value); resetParticles(true); syncUI(); persist(); });
    $('trailLen').addEventListener('input', (e) => { state.trailLen = Number(e.target.value); resetParticles(true); syncUI(); persist(); });
    $('trailW').addEventListener('input', (e) => { state.trailW = Number(e.target.value); syncUI(); persist(); });

    // ======================================================== rendering
    let counts = { live: 0, dying: 0, haze: 0 };
    function uploadLists() {
      const w = world;
      if (w.kind === 'nd') {
        const live = W.nd_n_live(w.h), dying = W.nd_n_dying(w.h), haze = W.nd_haze_len(w.h);
        upload(instB, u32(W.nd_inst_ptr(w.h), 2 * (live + dying)));
        upload(hazeB, u32(W.nd_haze_ptr(w.h), 2 * haze));
        counts = { live, dying, haze };
      } else {
        const live = W.hy_n_live(w.h), dying = W.hy_n_dying(w.h), haze = W.hy_haze_len(w.h);
        upload(instB, u32(W.hy_inst_ptr(w.h), 2 * (live + dying)));
        upload(hazeB, u32(W.hy_haze_ptr(w.h), 2 * haze));
        counts = { live, dying, haze };
      }
      dirty = false;
    }

    function setColorUniforms(u, viewMat) {
      gl.uniform1i(u.uColor, COLOR_ID[state.color]);
      gl.uniform1f(u.uRef, 0.55);
      gl.uniformMatrix3fv(u.uViewRot, false, new Float32Array([viewMat[0], viewMat[1], viewMat[2], viewMat[4], viewMat[5], viewMat[6], viewMat[8], viewMat[9], viewMat[10]]));
    }
    function setNdPos(u) {
      const w = world;
      gl.uniform3f(u.uDims, w.dims[0], w.dims[1], w.dims[2]);
      gl.uniform3f(u.uExt, w.ext[0], w.ext[1], w.ext[2]);
      gl.uniform1i(u.uUnfold, w.unfold ? 1 : 0);
      gl.uniform1f(u.uSide, w.n);
      gl.uniform4fv(u.uPX, w.P[0]); gl.uniform4fv(u.uPY, w.P[1]); gl.uniform4fv(u.uPZ, w.P[2]);
    }
    function setHy(u) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, matTex);
      gl.uniform1i(u.uMats, 0);
      gl.uniformMatrix4fv(u.uLV, false, L.f32ColMajor(world.V));
      gl.uniform1i(u.uModel, state.hyView === 'ball' ? 0 : 1);
      gl.uniform1f(u.uR, BALL_R);
      gl.uniform1f(u.uK, HY_K);
    }

    function render(t, B) {
      const w = world;
      const cw = canvas.width, ch = canvas.height;
      const inside = hyInside();
      const ref = w.kind === 'hy' ? BALL_R * 2 : Math.hypot(...w.ext);
      const view = lookAt(B.eye, inside ? B.target : cam.target, [0, 1, 0]);
      const near = inside ? 0.02 : Math.max(0.05, cam.dist * 0.002);
      const proj = perspective(FOVY, cw / ch, near, inside ? BALL_R * 3 : cam.dist + ref * 4);
      const vp = mul(proj, view);
      if (dirty) uploadLists();

      gl.viewport(0, 0, cw, ch);
      gl.clearColor(0.015, 0.017, 0.035, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);

      if (state.floor && !inside) {
        const fy = w.kind === 'hy' ? -BALL_R * 1.15 : -w.ext[1] / 2 - 0.6;
        gl.useProgram(P.floor.p);
        gl.uniformMatrix4fv(P.floor.u.uVP, false, vp);
        gl.uniform1f(P.floor.u.uSize, ref * 3);
        gl.uniform1f(P.floor.u.uY, fy);
        gl.uniform1f(P.floor.u.uN, ref * 0.7);
        gl.uniform1f(P.floor.u.uCell, w.kind === 'hy' ? 5 : Math.max(1, Math.round(ref / 120)));
        gl.bindVertexArray(quadVA);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      if (!inside) {
        gl.useProgram(P.line.p);
        gl.uniformMatrix4fv(P.line.u.uVP, false, vp);
        gl.uniform4f(P.line.u.uCol, 0.45, 0.6, 1.0, w.kind === 'hy' ? 0.16 : 0.28);
        gl.bindVertexArray(lineVA);
        gl.drawArrays(gl.LINES, 0, lineCount);
      }

      // Cubes: solid, then the additive glow shell.
      const cube = w.kind === 'nd' ? P.nd : P.hy;
      const n = counts.live + (t < 1 ? counts.dying : 0);
      const setCube = (pass, scale) => {
        const u = cube.u;
        gl.uniformMatrix4fv(u.uVP, false, vp);
        gl.uniform3f(u.uEye, B.eye[0], B.eye[1], B.eye[2]);
        gl.uniform1f(u.uT, t);
        gl.uniform1f(u.uScale, scale);
        gl.uniform1i(u.uPass, pass);
        setColorUniforms(u, view);
        gl.uniform1i(u.uHasW, w.kind === 'nd' && w.d > 3 ? 1 : 0);
        if (w.kind === 'nd') {
          setNdPos(u);
          gl.uniform1i(u.uMode, w.mode);
          gl.uniform1f(u.uShift, shiftAnim);
          gl.uniform1f(u.uFogN, Math.max(...w.ext));
          gl.uniform1f(u.uHyFog, 0);
          gl.uniform1i(u.uDerivN, 0);
        } else {
          setHy(u);
          gl.uniform1i(u.uSkip, inside ? 0 : -1);
          gl.uniform1f(u.uFogN, BALL_R);
          gl.uniform1f(u.uHyFog, inside ? 0.55 : 0.0001);
          gl.uniform1i(u.uDerivN, 1);
        }
      };
      gl.useProgram(cube.p);
      gl.bindVertexArray(cubeVA);
      if (state.cells && n > 0) {
        gl.depthMask(true);
        gl.disable(gl.BLEND);
        setCube(PASS_SOLID, CUBE_SCALE);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, n);
        if (state.glow) {
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.ONE, gl.ONE);
          gl.depthMask(false);
          setCube(PASS_GLOW, 1.0);
          gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, n);
        }
      }

      // Flow haze.
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.depthMask(false);
      if (state.field && counts.haze > 0) {
        const u = P.haze.u;
        gl.useProgram(P.haze.p);
        gl.uniformMatrix4fv(u.uView, false, view);
        gl.uniformMatrix4fv(u.uProj, false, proj);
        setColorUniforms(u, view);
        if (w.kind === 'nd') {
          gl.uniform1i(u.uKind, 0);
          gl.uniform1i(u.uSkip, -1);
          setNdPos(u);
          gl.uniform1f(u.uSize, 1.25 * Math.max(1, w.flowScale) * (w.mode === 1 ? 1.4 : 1));
        } else {
          gl.uniform1i(u.uKind, 1);
          setHy(u);
          gl.uniform1f(u.uSize, 1.15);
          gl.uniform1f(u.uHyD, HY_D);
          gl.uniform1i(u.uSkip, inside ? 0 : -1);
        }
        const gain = (state.cells ? 0.22 : 0.45) * (w.kind === 'nd' && w.flowScale > 1 ? 1.4 : 1);
        gl.uniform1f(u.uGain, gain);
        gl.bindVertexArray(hazeVA);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, counts.haze);
      }

      // Trails.
      if (state.trails && PT.ok && PT.segCount > 0) {
        const u = P.trail.u;
        gl.useProgram(P.trail.p);
        gl.uniformMatrix4fv(u.uVP, false, vp);
        gl.uniform2f(u.uRes, cw, ch);
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        gl.uniform1f(u.uWidth, state.trailW * dpr);
        gl.uniform1f(u.uGain, state.cells ? 0.8 : 1.1);
        gl.uniform1i(u.uHead, PT.head); gl.uniform1i(u.uLen, PT.K); gl.uniform1i(u.uCount, PT.n);
        setColorUniforms(u, view);
        gl.bindVertexArray(trailVA);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, PT.segCount);
      }

      // Hover ghosts: where a click adds (cyan) and which cell a right-click removes (red).
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(cube.p);
      gl.bindVertexArray(hoverVA);
      setCube(PASS_HOVER, 1.02);
      const ghost = (lin, rgba) => {
        if (lin < 0) return;
        upload(hoverB, new Uint32Array([lin, 0]));
        gl.uniform4fv(cube.u.uHoverColor, rgba);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, 1);
      };
      ghost(hover.place, [0.55, 0.95, 1.0, 0.3]);
      if (hover.hit !== hover.place) ghost(hover.hit, [1.0, 0.3, 0.35, 0.42]);
      gl.depthMask(true);
      gl.bindVertexArray(null);
      return n;
    }

    let drawn = 0;
    function updateHud(now) {
      if (now - hudT < 200) return;
      hudT = now;
      $('st-gen').textContent = fmt(generation());
      $('st-alive').textContent = fmt(alive());
      $('st-cells').textContent = fmt(world.cells);
      $('st-draw').textContent = fmt(drawn);
      $('st-step').textContent = stepMs ? stepMs.toFixed(1) + ' ms' : '–';
      $('st-fps').textContent = fmt(fps);
    }

    // ======================================================== main loop
    function frame(now) {
      const dt = clamp(now - lastNow, 0, 100);
      lastNow = now;
      time += dt / 1000;
      if (dt > 0) fps = fps * 0.92 + (1000 / dt) * 0.08;

      let stepped = false;
      const interval = 1000 / state.speed;
      const dur = Math.min(interval, 200);
      sinceStep += dt;
      if (state.running) {
        let spent = 0;
        let steps = 0;
        while (sinceStep >= interval && steps < 8 && spent < FRAME_BUDGET_MS) {
          spent += doStep();
          sinceStep -= interval;
          steps++;
          stepped = true;
        }
        if (sinceStep >= interval) sinceStep = 0; // fell behind: drop the backlog
        if (state.support) lifeSupport(dt / 1000);
      } else if (sinceStep > dur) {
        sinceStep = dur;
      }
      const t = clamp(sinceStep / dur, 0, 1);

      if (world.kind === 'hy') updateHyperView(dt / 1000);
      if (state.orbit && !ptr.orbiting && !ptr.panning && !hyInside()) cam.yaw += dt * 0.00022;
      const B = camBasis();
      hover = ptr.inside && !ptr.orbiting && !ptr.panning ? pickAt(ptr.x, ptr.y) : NO_HOVER;
      if (state.draw && ptr.down && ptr.inside && !ptr.orbiting) {
        if (ptr.button === 0) paint(hover, true);
        else if (ptr.button === 2) paint(hover, false);
      }
      PT.segCount = state.trails && PT.ok ? updateParticles(dt / 1000) : 0;
      drawn = render(t, B);
      if (state.sound && stepped) sing(B);
      updateHud(now);
      requestAnimationFrame(frame);
    }

    // ======================================================== start
    resize();
    rebuild();
    $('btn-play').textContent = 'Pause';
    requestAnimationFrame((now) => { lastNow = now; requestAnimationFrame(frame); });

    // Handle for the browser console and for automated checks.
    window.__life = {
      W, state, cam, fly,
      get world() { return world; },
      setSpace, setView, setColor, toggle, reseed, surprise, setDraw, setSound, manualStep, toggleNeighbourhood,
      applyRuleText, parseRule, pickAt,
      stats: () => ({ gen: generation(), alive: alive(), drawn, fps, stepMs, counts, trails: PT.segCount || 0 }),
    };
  }

  main().catch((err) => {
    console.error(err);
    const el = $('fatal');
    el.textContent = 'Could not start the simulation: ' + (err && err.message ? err.message : String(err));
    el.classList.add('show');
  });
})();
