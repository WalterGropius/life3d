/* 3D Life: browser front end.
 * The simulation is Rust compiled to WebAssembly (life3d/src/sim.rs). This
 * script owns the UI, the orbit camera, input handling and the WebGL2 renderer. */
(() => {
  'use strict';

  const MAX_STEPS_PER_FRAME = 8;
  const FOVY = (45 * Math.PI) / 180;
  const CUBE_SCALE = 0.9;
  const PASS_SOLID = 0;
  const PASS_HOVER = 1;
  const PASS_GLOW = 2;

  // Presets are indexed by the <select id="rule-preset"> values.
  // Index 0 is the default. It was picked by searching for rules that keep
  // changing at a moderate density. The two classic 3D rules collapse to still
  // lifes from random starts.
  const RULE_PRESETS = [
    { birth: 1 << 5, survive: (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9) }, // B5/S6789 (lively)
    { birth: 1 << 6, survive: (1 << 5) | (1 << 6) | (1 << 7) },             // 5766 · B6/S567
    { birth: 1 << 5, survive: (1 << 4) | (1 << 5) },                       // 4555 · B5/S45
  ];

  const $ = (id) => document.getElementById(id);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const fmt = (n) => Math.round(n).toLocaleString('en-US');
  const randomSeed = () => (Math.random() * 4294967296) >>> 0;

  // ---------- rule notation: B6/S567, or B10,11/S4-7 for counts above 9 ----------
  function maskSpec(mask) {
    const ks = [];
    for (let k = 0; k <= 26; k++) if (mask & (1 << k)) ks.push(k);
    return ks.some((k) => k > 9) ? ks.join(',') : ks.join('');
  }
  function formatRule(birth, survive) {
    return `B${maskSpec(birth)}/S${maskSpec(survive)}`;
  }
  function specMask(spec) {
    if (spec === '') return 0;
    const tokens = /[,-]/.test(spec) ? spec.split(',') : spec.split('');
    let mask = 0;
    for (const tok of tokens) {
      const m = /^(\d+)(?:-(\d+))?$/.exec(tok);
      if (!m) return null;
      const lo = Number(m[1]);
      const hi = m[2] === undefined ? lo : Number(m[2]);
      if (lo > hi || hi > 26) return null;
      for (let k = lo; k <= hi; k++) mask |= 1 << k;
    }
    return mask;
  }
  function parseRule(text) {
    const s = text.replace(/\s+/g, '').toUpperCase();
    const m = /^B([\d,-]*)\/?S([\d,-]*)$/.exec(s);
    if (!m) return null;
    const birth = specMask(m[1]);
    const survive = specMask(m[2]);
    return birth === null || survive === null ? null : { birth, survive };
  }
  function randomRule() {
    const rnd = (a, b) => a + Math.floor(Math.random() * (b - a + 1));
    let birth = 0;
    for (let i = rnd(1, 3); i > 0; i--) birth |= 1 << rnd(3, 9);
    const lo = rnd(2, 8);
    const hi = lo + rnd(0, 4);
    let survive = 0;
    for (let k = lo; k <= hi; k++) survive |= 1 << k;
    return { birth, survive };
  }

  // ---------- small vector / matrix helpers (column-major, like GL) ----------
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => {
    const l = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
  };
  function perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }
  function lookAt(eye, target, up) {
    const z = norm(sub(eye, target));
    const x = norm(cross(up, z));
    const y = cross(z, x);
    return new Float32Array([
      x[0], y[0], z[0], 0,
      x[1], y[1], z[1], 0,
      x[2], y[2], z[2], 0,
      -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
    ]);
  }
  function mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        let s = 0;
        for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
        o[c * 4 + r] = s;
      }
    }
    return o;
  }

  // ---------- shaders ----------
  const CUBE_VS = `#version 300 es
precision highp float;
precision highp int;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;
layout(location = 2) in uint aPacked;
uniform mat4 uVP;
uniform float uN;
uniform float uT;
uniform float uScale;
out vec3 vN;
out vec3 vW;
out float vAge;
out float vDying;

float easeOutBack(float x) {
  const float c1 = 1.70158;
  const float c3 = c1 + 1.0;
  float y = x - 1.0;
  return 1.0 + c3 * y * y * y + c1 * y * y;
}

void main() {
  uint lin = aPacked & 0x3FFFFFu;
  uint age = (aPacked >> 22u) & 0x7Fu;
  uint dying = (aPacked >> 29u) & 1u;
  uint n = uint(uN + 0.5);
  uint x = lin % n;
  uint y = (lin / n) % n;
  uint z = lin / (n * n);
  vec3 c = vec3(float(x), float(y), float(z)) + vec3(0.5) - vec3(uN * 0.5);
  float prog = 1.0;
  if (dying == 1u) {
    prog = 1.0 - uT;          // shrink away
  } else if (age == 1u) {
    prog = easeOutBack(uT);   // pop in
  }
  prog = max(prog, 0.0);
  vec3 w = c + aPos * (uScale * prog);
  vN = aNrm;
  vW = w;
  vAge = float(age);
  vDying = float(dying);
  gl_Position = uVP * vec4(w, 1.0);
}`;

  const CUBE_FS = `#version 300 es
precision highp float;
precision highp int;
in vec3 vN;
in vec3 vW;
in float vAge;
in float vDying;
uniform vec3 uEye;
uniform float uN;
uniform int uColorMode;
uniform int uPass;
uniform vec4 uHoverColor;
out vec4 fragColor;

vec3 pal(float t) {
  return 0.5 + 0.5 * cos(6.28318 * (vec3(t) + vec3(0.0, 0.33, 0.67)));
}

void main() {
  if (uPass == 1) {
    fragColor = uHoverColor;
    return;
  }
  vec3 n = normalize(vN);
  vec3 toEye = uEye - vW;
  float dist = length(toEye);
  vec3 V = toEye / max(dist, 1e-4);
  float fres = pow(1.0 - clamp(dot(n, V), 0.0, 1.0), 3.0);
  float h = clamp(vW.y / uN + 0.5, 0.0, 1.0);
  float alive = 1.0 - vDying;
  float fresh = exp(-max(vAge - 1.0, 0.0) * 0.5) * alive;

  vec3 base;
  if (vDying > 0.5) {
    base = vec3(1.0, 0.2, 0.25);
  } else if (uColorMode == 0) {
    base = pal(0.05 + vAge * 0.021);
  } else if (uColorMode == 1) {
    base = pal(0.72 - 0.62 * h);
  } else {
    base = mix(vec3(0.05, 0.95, 1.0), vec3(1.0, 0.12, 0.75), h);
  }
  base = mix(base, vec3(1.0, 0.96, 0.85), fresh * 0.6);

  if (uPass == 2) {                       // additive halo shell
    fragColor = vec4(base * (0.05 + 0.6 * fres), 1.0);
    return;
  }

  vec3 L1 = normalize(vec3(0.45, 0.85, 0.35));
  vec3 L2 = normalize(vec3(-0.7, 0.3, -0.6));
  float d1 = max(dot(n, L1), 0.0);
  float d2 = max(dot(n, L2), 0.0);
  vec3 hemi = mix(vec3(0.05, 0.035, 0.09), vec3(0.3, 0.35, 0.48), 0.5 + 0.5 * n.y);
  vec3 col = base * (hemi + d1 * vec3(1.0, 0.95, 0.88) * 0.85 + d2 * vec3(0.4, 0.55, 1.0) * 0.25);
  col += base * fres * 0.6;
  col += base * fresh * 0.45;
  float fog = 1.0 - exp(-max(dist - uN * 0.8, 0.0) * 1.6 / uN);
  col = mix(col, vec3(0.015, 0.017, 0.035), clamp(fog, 0.0, 0.92));
  col = 1.0 - exp(-col * 1.6);
  fragColor = vec4(col, 1.0);
}`;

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
uniform float uN;
out vec4 fragColor;
void main() {
  vec2 g = vW.xz;
  vec2 dd = abs(fract(g + 0.5) - 0.5) / max(fwidth(g), vec2(1e-4));
  float line = 1.0 - clamp(min(dd.x, dd.y), 0.0, 1.0);
  float r = length(g) / uN;
  float fade = exp(-r * r * 1.6);
  vec3 col = mix(vec3(0.08, 0.10, 0.2), vec3(0.42, 0.62, 1.0), line);
  fragColor = vec4(col, (0.06 + 0.32 * line) * fade);
}`;

  const LINE_VS = `#version 300 es
layout(location = 0) in vec3 aPos;
uniform mat4 uVP;
void main() {
  gl_Position = uVP * vec4(aPos, 1.0);
}`;

  const LINE_FS = `#version 300 es
precision highp float;
uniform vec4 uCol;
out vec4 fragColor;
void main() {
  fragColor = uCol;
}`;

  // ---------- geometry ----------
  function cubeVertices() {
    // 36 vertices: position (3) + normal (3) per vertex, unit cube centred on origin.
    const out = [];
    for (let axis = 0; axis < 3; axis++) {
      for (const sgn of [-1, 1]) {
        const nrm = [0, 0, 0];
        nrm[axis] = sgn;
        const a = (axis + 1) % 3;
        const b = (axis + 2) % 3;
        const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([ua, vb]) => {
          const p = [0, 0, 0];
          p[axis] = sgn * 0.5;
          p[a] = ua * 0.5;
          p[b] = vb * 0.5;
          return p;
        });
        for (const i of [0, 1, 2, 0, 2, 3]) out.push(...corners[i], ...nrm);
      }
    }
    return new Float32Array(out);
  }

  function boxEdges(n) {
    const h = n / 2;
    const c = [
      [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
      [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h],
    ];
    const e = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
    const v = [];
    for (const [a, b] of e) v.push(...c[a], ...c[b]);
    return new Float32Array(v);
  }

  // ---------- state ----------
  const state = {
    running: true,
    speed: 10,
    size: 96,
    birth: RULE_PRESETS[0].birth,
    survive: RULE_PRESETS[0].survive,
    shape: 2, // shell
    density: 0.2,
    brush: 2,
    colorMode: 0,
    orbit: true,
    glow: true,
    floor: true,
    draw: false,
  };
  const cam = { yaw: 0.6, pitch: 0.38, dist: 200, target: [0, 0, 0] };
  const ptr = {
    x: 0, y: 0, inside: false,
    down: false, button: -1, moved: false,
    sx: 0, sy: 0, lx: 0, ly: 0,
    orbiting: false, panning: false,
  };
  const NO_HOVER = { place: -1, hit: -1 };

  let sim = 0;
  let sinceStep = 0;
  let lastNow = performance.now();
  let fps = 60;
  let stepMs = 0;
  let buildMs = 0;
  let lastCount = 0;
  let hudT = 0;
  let hover = NO_HOVER;

  function camBasis() {
    const cp = Math.cos(cam.pitch);
    const eye = [
      cam.target[0] + cam.dist * cp * Math.sin(cam.yaw),
      cam.target[1] + cam.dist * Math.sin(cam.pitch),
      cam.target[2] + cam.dist * cp * Math.cos(cam.yaw),
    ];
    const fwd = norm(sub(cam.target, eye));
    const right = norm(cross(fwd, [0, 1, 0]));
    const up = cross(right, fwd);
    return { eye, fwd, right, up };
  }

  async function main() {
    const canvas = $('view');
    const gl = canvas.getContext('webgl2', { antialias: true, powerPreference: 'high-performance' });
    if (!gl) throw new Error('This browser has no WebGL2, which the renderer needs.');

    // ---------- WebAssembly ----------
    const bin = atob(WASM_B64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const { instance } = await WebAssembly.instantiate(bytes, {});
    const W = instance.exports;

    // ---------- GL helpers ----------
    function compile(type, src) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }
    function program(vs, fs) {
      const p = gl.createProgram();
      gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
      gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      return p;
    }
    function uniformTable(p) {
      const table = {};
      const count = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
      for (let i = 0; i < count; i++) {
        const info = gl.getActiveUniform(p, i);
        table[info.name] = gl.getUniformLocation(p, info.name);
      }
      return table;
    }

    const cubeP = program(CUBE_VS, CUBE_FS);
    const cubeU = uniformTable(cubeP);
    const floorP = program(FLOOR_VS, FLOOR_FS);
    const floorU = uniformTable(floorP);
    const lineP = program(LINE_VS, LINE_FS);
    const lineU = uniformTable(lineP);

    // Cube geometry, shared by the solid/glow pass and the hover ghosts.
    const cubeBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, cubeBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cubeVertices(), gl.STATIC_DRAW);

    // Instance buffer sized for the largest grid (160^3 packed u32s).
    const instBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
    gl.bufferData(gl.ARRAY_BUFFER, 160 * 160 * 160 * 4, gl.DYNAMIC_DRAW);

    const hoverBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, hoverBuf);
    gl.bufferData(gl.ARRAY_BUFFER, 4, gl.DYNAMIC_DRAW);

    function cubeVAO(instanceBuffer) {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, cubeBuf);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
      gl.bindBuffer(gl.ARRAY_BUFFER, instanceBuffer);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribIPointer(2, 1, gl.UNSIGNED_INT, 4, 0);
      gl.vertexAttribDivisor(2, 1);
      gl.bindVertexArray(null);
      return vao;
    }
    const cubeVertexArray = cubeVAO(instBuf);
    const hoverVertexArray = cubeVAO(hoverBuf);

    const quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const quadVertexArray = gl.createVertexArray();
    gl.bindVertexArray(quadVertexArray);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    const lineBuf = gl.createBuffer();
    const lineVertexArray = gl.createVertexArray();
    gl.bindVertexArray(lineVertexArray);
    gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    function uploadBox(n) {
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
      gl.bufferData(gl.ARRAY_BUFFER, boxEdges(n), gl.STATIC_DRAW);
    }

    // ---------- simulation control ----------
    function reseed() {
      W.sim_randomize(sim, state.density, state.shape, randomSeed());
      sinceStep = 0; // newborn cells pop in, which reads nicely
    }

    function setSize(n) {
      state.size = n;
      if (sim) W.sim_free(sim);
      sim = W.sim_new(n, randomSeed());
      W.sim_set_rule(sim, state.birth, state.survive);
      cam.dist = n * 2.6;
      uploadBox(n);
      $('size').value = String(n);
      reseed();
    }

    function applyRule(birth, survive) {
      state.birth = birth;
      state.survive = survive;
      W.sim_set_rule(sim, birth, survive);
      $('rule-text').value = formatRule(birth, survive);
      const idx = RULE_PRESETS.findIndex((p) => p.birth === birth && p.survive === survive);
      $('rule-preset').value = String(idx);
      $('rule-err').textContent = '';
    }

    function doStep() {
      const t0 = performance.now();
      W.sim_step(sim);
      const ms = performance.now() - t0;
      stepMs = stepMs ? stepMs * 0.9 + ms * 0.1 : ms;
    }

    function manualStep() {
      doStep();
      sinceStep = 0;
    }

    function togglePlay() {
      state.running = !state.running;
      $('btn-play').textContent = state.running ? 'Pause' : 'Play';
    }

    function clearAll() {
      W.sim_clear(sim);
      sinceStep = 0;
    }

    function surprise() {
      const preset = RULE_PRESETS[Math.floor(Math.random() * RULE_PRESETS.length)];
      const rule = Math.random() < 0.5 ? preset : randomRule();
      applyRule(rule.birth, rule.survive);
      state.shape = Math.floor(Math.random() * 3);
      $('shape').value = String(state.shape);
      state.density = 0.18 + Math.random() * 0.22;
      $('density').value = String(Math.round(state.density * 100));
      state.colorMode = Math.floor(Math.random() * 3);
      $('color').value = String(state.colorMode);
      state.running = true;
      $('btn-play').textContent = 'Pause';
      updateLabels();
      reseed();
    }

    function setDraw(on) {
      state.draw = on;
      $('draw').checked = on;
      document.body.classList.toggle('draw', on);
    }

    function updateLabels() {
      $('v-speed').textContent = String(state.speed);
      $('v-density').textContent = Math.round(state.density * 100) + '%';
      $('v-brush').textContent = String(state.brush);
    }

    // ---------- picking and camera ----------
    function pickAt(x, y) {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      const B = camBasis();
      const tanH = Math.tan(FOVY / 2);
      const nx = ((2 * x) / w - 1) * (w / h) * tanH;
      const ny = (1 - (2 * y) / h) * tanH;
      const d = norm([
        B.fwd[0] + B.right[0] * nx + B.up[0] * ny,
        B.fwd[1] + B.right[1] * nx + B.up[1] * ny,
        B.fwd[2] + B.right[2] * nx + B.up[2] * ny,
      ]);
      const half = state.size / 2; // grid space is [0, n]^3, world space is centred
      W.sim_pick(sim, B.eye[0] + half, B.eye[1] + half, B.eye[2] + half, d[0], d[1], d[2]);
      return { place: W.sim_pick_place(sim), hit: W.sim_pick_hit(sim) };
    }

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
      const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
    }

    // ---------- input ----------
    canvas.addEventListener('pointerdown', (e) => {
      canvas.setPointerCapture(e.pointerId);
      ptr.down = true;
      ptr.button = e.button;
      ptr.moved = false;
      ptr.sx = ptr.lx = e.clientX;
      ptr.sy = ptr.ly = e.clientY;
      // Orbit: middle button, or left button outside draw mode (or with Alt/Shift while drawing).
      ptr.orbiting = e.button === 1 || (e.button === 0 && (!state.draw || e.altKey || e.shiftKey));
      ptr.panning = e.button === 2 && !state.draw;
    });
    canvas.addEventListener('pointermove', (e) => {
      ptr.x = e.clientX;
      ptr.y = e.clientY;
      ptr.inside = true;
      if (!ptr.down) return;
      const dx = e.clientX - ptr.lx;
      const dy = e.clientY - ptr.ly;
      ptr.lx = e.clientX;
      ptr.ly = e.clientY;
      if (Math.hypot(e.clientX - ptr.sx, e.clientY - ptr.sy) > 4) ptr.moved = true;
      if (ptr.orbiting) {
        cam.yaw -= dx * 0.006;
        cam.pitch = clamp(cam.pitch + dy * 0.005, -1.45, 1.45);
      } else if (ptr.panning) {
        const k = cam.dist * 0.0015;
        const B = camBasis();
        for (let a = 0; a < 3; a++) {
          cam.target[a] += -B.right[a] * dx * k + B.up[a] * dy * k;
        }
      }
    });
    canvas.addEventListener('pointerup', (e) => {
      // A press that never moved is a click: add with left, remove with right.
      if (ptr.down && !ptr.moved && !state.draw) {
        const p = pickAt(e.clientX, e.clientY);
        if (ptr.button === 0 && p.place >= 0) W.sim_paint(sim, p.place, state.brush, 1);
        if (ptr.button === 2 && p.hit >= 0) W.sim_paint(sim, p.hit, state.brush, 0);
      }
      ptr.down = false;
      ptr.button = -1;
      ptr.orbiting = false;
      ptr.panning = false;
      try { canvas.releasePointerCapture(e.pointerId); } catch (_) { /* already released */ }
    });
    canvas.addEventListener('pointerleave', () => { ptr.inside = false; });
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      cam.dist = clamp(cam.dist * Math.exp(e.deltaY * 0.0012), state.size * 0.4, state.size * 6);
    }, { passive: false });

    window.addEventListener('keydown', (e) => {
      const tag = e.target && e.target.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      switch (e.code) {
        case 'Space': e.preventDefault(); togglePlay(); break;
        case 'KeyS': case 'ArrowRight': manualStep(); break;
        case 'KeyR': reseed(); break;
        case 'KeyC': clearAll(); break;
        case 'KeyD': setDraw(!state.draw); break;
        case 'KeyA': state.orbit = !state.orbit; $('orbit').checked = state.orbit; break;
        case 'KeyH': document.body.classList.toggle('hide-ui'); break;
        default: break;
      }
    });
    window.addEventListener('resize', resize);

    // ---------- UI wiring ----------
    $('btn-play').addEventListener('click', togglePlay);
    $('btn-step').addEventListener('click', manualStep);
    $('btn-random').addEventListener('click', reseed);
    $('btn-clear').addEventListener('click', clearAll);
    $('btn-surprise').addEventListener('click', surprise);
    $('speed').addEventListener('input', (e) => { state.speed = Number(e.target.value); updateLabels(); });
    $('density').addEventListener('input', (e) => { state.density = Number(e.target.value) / 100; updateLabels(); });
    $('brush').addEventListener('input', (e) => { state.brush = Number(e.target.value); updateLabels(); });
    $('shape').addEventListener('change', (e) => { state.shape = Number(e.target.value); });
    $('color').addEventListener('change', (e) => { state.colorMode = Number(e.target.value); });
    $('size').addEventListener('change', (e) => setSize(Number(e.target.value)));
    $('orbit').addEventListener('change', (e) => { state.orbit = e.target.checked; });
    $('glow').addEventListener('change', (e) => { state.glow = e.target.checked; });
    $('floor').addEventListener('change', (e) => { state.floor = e.target.checked; });
    $('draw').addEventListener('change', (e) => setDraw(e.target.checked));
    $('rule-preset').addEventListener('change', (e) => {
      const i = Number(e.target.value);
      if (i >= 0) applyRule(RULE_PRESETS[i].birth, RULE_PRESETS[i].survive);
    });
    const commitRuleText = (e) => {
      const r = parseRule(e.target.value);
      if (!r) {
        $('rule-err').textContent = 'Use B…/S…, e.g. B6/S567 or B5,6/S10-12';
        return;
      }
      applyRule(r.birth, r.survive);
    };
    $('rule-text').addEventListener('change', commitRuleText);
    $('rule-text').addEventListener('keydown', (e) => { if (e.key === 'Enter') e.target.blur(); });
    $('btn-rule-random').addEventListener('click', () => {
      const r = randomRule();
      applyRule(r.birth, r.survive);
    });
    $('btn-surprise').title = 'Random rule, seed and colours, then play';

    // ---------- renderer state ----------
    const cubeVA = cubeVertexArray;
    const quadVA = quadVertexArray;
    const lineVA = lineVertexArray;
    const hoverVA = hoverVertexArray;

    function setCube(vp, eye, t, pass, scale) {
      gl.uniformMatrix4fv(cubeU.uVP, false, vp);
      gl.uniform3f(cubeU.uEye, eye[0], eye[1], eye[2]);
      gl.uniform1f(cubeU.uN, state.size);
      gl.uniform1f(cubeU.uT, t);
      gl.uniform1f(cubeU.uScale, scale);
      gl.uniform1i(cubeU.uColorMode, state.colorMode);
      gl.uniform1i(cubeU.uPass, pass);
    }

    function drawHover(lin, rgba) {
      if (lin < 0) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, hoverBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, new Uint32Array([lin]));
      gl.uniform4fv(cubeU.uHoverColor, rgba);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, 1);
    }

    function render(t, B) {
      const w = canvas.width;
      const h = canvas.height;
      const half = state.size / 2;
      const view = lookAt(B.eye, cam.target, [0, 1, 0]);
      const proj = perspective(FOVY, w / h, 0.5, state.size * 14);
      const vp = mul(proj, view);

      gl.viewport(0, 0, w, h);
      gl.clearColor(0.015, 0.017, 0.035, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);

      if (state.floor) {
        gl.useProgram(floorP);
        gl.uniformMatrix4fv(floorU.uVP, false, vp);
        gl.uniform1f(floorU.uSize, state.size * 4);
        gl.uniform1f(floorU.uY, -half - 0.6);
        gl.uniform1f(floorU.uN, state.size);
        gl.bindVertexArray(quadVA);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }

      gl.useProgram(lineP);
      gl.uniformMatrix4fv(lineU.uVP, false, vp);
      gl.uniform4f(lineU.uCol, 0.45, 0.6, 1.0, 0.28);
      gl.bindVertexArray(lineVA);
      gl.drawArrays(gl.LINES, 0, 24);

      // Cubes: upload this frame's list, then draw solid, glow and hover passes.
      const t0 = performance.now();
      const count = W.sim_build(sim, t);
      if (count > 0) {
        const list = new Uint32Array(W.memory.buffer, W.sim_instances_ptr(sim), count);
        gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, list);
      }
      const ms = performance.now() - t0;
      buildMs = buildMs ? buildMs * 0.9 + ms * 0.1 : ms;
      lastCount = count;

      gl.useProgram(cubeP);
      gl.bindVertexArray(cubeVA);
      if (count > 0) {
        gl.depthMask(true);
        gl.disable(gl.BLEND);
        setCube(vp, B.eye, t, PASS_SOLID, CUBE_SCALE);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, count);

        if (state.glow) {
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.ONE, gl.ONE);
          gl.depthMask(false);
          setCube(vp, B.eye, t, PASS_GLOW, 1.0);
          gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, count);
        }
      }

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.bindVertexArray(hoverVA);
      setCube(vp, B.eye, t, PASS_HOVER, 1.02);
      drawHover(hover.place, [0.55, 0.95, 1.0, 0.3]);
      drawHover(hover.hit, [1.0, 0.3, 0.35, 0.42]);

      gl.depthMask(true);
      gl.bindVertexArray(null);
    }

    function updateHud(now) {
      if (now - hudT < 180) return;
      hudT = now;
      $('st-gen').textContent = fmt(W.sim_generation(sim));
      $('st-alive').textContent = fmt(W.sim_alive(sim));
      $('st-draw').textContent = fmt(lastCount);
      $('st-step').textContent = stepMs ? stepMs.toFixed(2) + ' ms' : '–';
      $('st-build').textContent = buildMs ? buildMs.toFixed(2) + ' ms' : '–';
      $('st-fps').textContent = fmt(fps);
    }

    // ---------- main loop ----------
    function frame(now) {
      const dt = clamp(now - lastNow, 0, 100);
      lastNow = now;
      if (dt > 0) fps = fps * 0.92 + (1000 / dt) * 0.08;

      // Simulation clock. `t` in [0, 1] drives the birth/death animation between generations.
      const interval = 1000 / state.speed;
      const dur = Math.min(interval, 200);
      sinceStep += dt;
      if (state.running) {
        let steps = 0;
        while (sinceStep >= interval && steps < MAX_STEPS_PER_FRAME) {
          doStep();
          sinceStep -= interval;
          steps++;
        }
        if (sinceStep >= interval) sinceStep = 0; // fell far behind: drop the backlog
      } else if (sinceStep > dur) {
        sinceStep = dur;
      }
      const t = clamp(sinceStep / dur, 0, 1);

      if (state.orbit && !ptr.orbiting && !ptr.panning) cam.yaw += dt * 0.00022;
      const B = camBasis();
      hover = ptr.inside ? pickAt(ptr.x, ptr.y) : NO_HOVER;
      if (state.draw && ptr.down && ptr.inside && !ptr.orbiting) {
        if (ptr.button === 0 && hover.place >= 0) W.sim_paint(sim, hover.place, state.brush, 1);
        else if (ptr.button === 2 && hover.hit >= 0) W.sim_paint(sim, hover.hit, state.brush, 0);
      }

      render(t, B);
      updateHud(now);
      requestAnimationFrame(frame);
    }

    // ---------- start ----------
    resize();
    setSize(state.size);
    applyRule(state.birth, state.survive);
    updateLabels();
    $('btn-play').textContent = 'Pause';
    requestAnimationFrame((now) => { lastNow = now; requestAnimationFrame(frame); });

    // Handle for the browser console and for automated checks.
    window.__life = {
      W, state, cam,
      get sim() { return sim; },
      setSize, applyRule, reseed, surprise, setDraw,
    };
  }

  main().catch((err) => {
    console.error(err);
    const el = $('fatal');
    el.textContent = 'Could not start the simulation: ' + (err && err.message ? err.message : String(err));
    el.classList.add('show');
  });
})();
