# N-D Life

Game-of-Life-style cellular automata on a torus of 1 to 11 dimensions, plus
hyperbolic space (the order-5 cubic honeycomb {4,3,5}). The simulation is Rust,
compiled to WebAssembly and driven from a single HTML page that renders with
WebGL2. The flow colouring, flow haze, particle trails, boids, foam and life
support come from the 2D *Life Flow* page and are carried over to 3D.

![3D, a 2D world with its past below it, 4D, and hyperbolic space from outside and inside](docs/life.gif)

## Run it

The built page is in the repository, so a clone (or just that one file) is enough:

```bash
git clone https://github.com/WalterGropius/life3d && cd life3d
open dist/life3d.html     # self-contained: the wasm is embedded, no server needed
```

(`xdg-open` on Linux, `start` on Windows, or drag it into a browser.) It needs
WebGL2 and WebAssembly SIMD, which every current browser has.

To build it from source:

```bash
python3 build.py          # cargo build --release --target wasm32-unknown-unknown, then bundle
```

That takes Python 3 and Rust from [rustup](https://rustup.rs), which reads
`rust-toolchain.toml` and fetches the wasm target by itself. The core has no
dependencies. URL parameters pick the start: `?d=5&view=unfold&color=speed`,
`?space=h&view=inside`.

## Spaces and views

| Space | Grid | Views |
| --- | --- | --- |
| 1D | 128–1024 cells | **history stack**: each generation is a row, time goes up |
| 2D | 48²–160² | **history stack** (a 3D sculpture of the past) or **flat** |
| 3D | 32³–160³ | the grid itself |
| 4D–11D | side 4–45, at most 4,194,304 cells | **shadow**, **slice**, **unfold** |
| H³ | 12k–60k cubes of {4,3,5} | **poincaré ball**, **klein ball**, **inside** |

- **Shadow** sums each 3D column over all the hidden axes. Cube size shows how
  full the column is, and the *4th axis* colour mode shows where along axis 4 the
  column's cells sit (circular mean).
- **Slice** shows one 3D section, with a slider per hidden axis.
- **Unfold** shows every cell. Hidden axis *k* nests as blocks along display axis
  *k* mod 3, with gaps between the blocks.
- **H³**: five cubes meet at each edge, which is impossible in flat space. In the
  Poincaré ball, cells shrink towards the rim. In the Klein ball, faces stay flat.
  **Inside** puts the camera in the space: WASD/QE to fly, drag to look. The view
  re-anchors on the nearest cell as you move, so you never reach the edge of the
  generated region.

**Neighbourhoods**: Moore (3^d − 1, the whole box) or von Neumann (2d, face
neighbours). In 7D and up the Moore box holds thousands of cells and behaves like
mean field: no rule the search tried survived. So von Neumann is the default
there. In H³ "touching" counts all 110 cells that share a face, edge or vertex.
Cells near the region boundary have fewer, so counts are scaled to 110. "Faces"
counts the 6 face neighbours.

## Rules

B/S notation: `B6/S567` means a dead cell with 6 live neighbours is born, and a
live cell with 5, 6 or 7 survives.

- Counts above 9 are comma lists or ranges: `B10,11/S12-14`.
- Fractions of the neighbourhood work as in the 2D *Life Flow*:
  `B.25-.39/S.25-.45`. They are handy when the neighbourhood is in the
  thousands.

Each space and neighbourhood has its own presets and remembers your last rule.
The dice button gives a random rule that suits the neighbourhood size. The
presets above 3D come from `examples/search.rs` and were checked against the
page's seeding with `examples/probe.rs`.

## Colour and layers

| Colour | Meaning |
| --- | --- |
| flow | hue = direction the pattern moves (on screen), white = still |
| flow map | RGB = x, y, z of the flow |
| speed | heat palette, bright = fast |
| age, height, neon | classic palettes |
| 4th axis | hue = position along axis 4 (4D and up) |
| mono | plain |

The flow field is computed in Rust as in the 2D page:

- the first moment of the density change over the neighbourhood;
- an exponential moving average of that;
- two diffusion passes;
- coarsened for big grids.

Layers:

- **cells**: the cubes.
- **field**: additive flow haze.
- **trails**: particles advected by the flow, with count, length and width
  sliders.
- **boids**: the particles flock (alignment, cohesion, separation) and are
  steered by the flow.

Toggles:

- **foam**: rare spontaneous sparks.
- **life support**: reseeds patches when life dies out or freezes, and starts
  over when the grid is empty.
- **sound**: every generation strikes a chord. Cells born low in the picture play
  low notes, cells born high play high ones (a pentatonic scale), more births are
  louder, and left and right follow the camera. A still world is silent. Off at
  start, since browsers only allow sound after a click or a key.

Trails need a flow field in display coordinates, so they are off in H³ and in
unfolds of 8D and up, where blocks are smaller than one flow cell.

## Controls

| Input | Action |
| --- | --- |
| Drag (left) | Orbit (inside H³: look) |
| Right-drag | Pan (H³ balls: move through space) |
| Wheel | Zoom (inside H³: fly forward) |
| Click left / right | Add / remove a brush of cells |
| `D` | Draw mode: hold to paint or erase, Alt/Shift-drag still orbits |
| `1`–`9`, `0`, `-` | 1D–9D, 10D, 11D |
| `Y` | H³ |
| `V` / `N` / `K` | Cycle view / neighbourhood / colour |
| `E` `G` `T` `B` | Field, cells, trails, boids |
| `F` `L` | Foam, life support |
| `M` | Sound |
| `Space`, `S` or `→` | Play / pause, step |
| `R`, `C` | Reseed, clear |
| `[` `]` | Slower, faster |
| `A`, `H` | Auto-orbit (H³: drift), hide the panel |

Settings persist in `localStorage`. `window.__life` is a console handle.

## Layout

- `src/nd.rs`: the D-dimensional torus. Separable box sums (a 3-sum per axis)
  for Moore, cross sums for von Neumann, a naive reference stepper, seeding,
  painting and sparks.
- `src/display.rs`: turns an N-D grid into 3D voxels (history, slice, shadow,
  unfold). Also builds the flow field, the instanced draw list (exposed cubes,
  then dying ones), haze and picking.
- `src/hyper.rs`: the {4,3,5} honeycomb.
  - Cells are Lorentz matrices in the hyperboloid model, grown by face
    reflections.
  - It also finds the 110 neighbour slots and transports flow vectors between
    neighbouring cells' frames.
  - The simulation, flow, draw list and re-centring live here too.
- `src/lib.rs`: the C ABI (`nd_*`, `hy_*`) used by the page. No wasm-bindgen.
- `examples/bench.rs`, `examples/search.rs`, `examples/probe.rs`: benchmark,
  rule search, preset check.
- `web/index.html`, `web/app.js`: UI, cameras, particles and the WebGL2 renderer.
  Hyperbolic cells are drawn from a matrix texture and projected in the vertex
  shader.
- `build.py`: builds the wasm and inlines it into `dist/life3d.html`.
  `deploy/index.html` is a copy.
- `docs/gif.cjs`: records the picture at the top.

## Tests and benchmarks

```bash
cargo test --release                       # separable == naive in 1–11D, views, flow, honeycomb geometry
npm install && npx playwright install chromium   # once, for the browser tests
npm test                                   # the built page in headless Chromium, default rules, dist up to date
npm run bench                              # time and garbage per frame of the page
npm run gif                                # record docs/life.gif (needs ffmpeg)
cargo run --release --example bench       # step and display time per space and view
cargo run --release --example search 5    # rule search: D (Moore), vD (von Neumann), h, hf
```

The benchmark below was run natively (`cargo run --release --example bench`) in a
Linux container. "display" means flow, voxels and the draw list.

| D | side | cells | step | display | view |
| --- | --- | --- | --- | --- | --- |
| 1 | 1024 | 1,024 | 0.002 ms | 0.13 ms | history |
| 2 | 160 | 25,600 | 0.04 ms | 4.3 ms | history (160×160×96) |
| 3 | 96 | 884,736 | 1.6 ms | 7.6 ms | direct |
| 3 | 160 | 4,096,000 | 8.2 ms | 24.6 ms | direct |
| 4 | 24 | 331,776 | 0.56 ms | 1.4 / 2.7 ms | shadow / unfold |
| 6 | 8 | 262,144 | 0.56 ms | 0.11 ms | shadow |
| 9 | 4 | 262,144 | 0.76 ms | 0.15 ms | shadow |
| 11 | 4 | 4,194,304 | 35 ms | 2.8 / 17 ms | shadow / unfold |

| H³ region | usable cells | build | step + flow + draw list |
| --- | --- | --- | --- |
| 12k | 3,327 | 76 ms | 1.8 ms |
| 30k | 8,439 | 259 ms | 4.6 ms |
| 60k | 16,739 | 530 ms | 7.8 ms |

What a frame costs the page (`npm run bench`: headless Chromium in the same
container, drawing itself left out, mean over 240 frames):

| Scene | ms / frame | garbage / frame |
| --- | --- | --- |
| 3D 96³, 10 gen/s | 2.3 | 14 kB |
| 3D 160³, 10 gen/s | 8.9 | 13 kB |
| 3D 32³, trail count at its maximum (×16) | 2.4 | 13 kB |
| 3D 96³, boids | 5.7 | 6 kB |
| H³ 30k | 1.6 | 16 kB |

The page steps at most 28 ms of simulation per frame and drops any backlog, so
big grids run slower but stay responsive.
