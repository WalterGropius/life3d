# 3D Life

A Game-of-Life-style cellular automaton in 3D. The simulation is Rust, compiled
to WebAssembly and driven from a single HTML page that renders with WebGL2.

## Run it

```bash
python3 build.py          # cargo build --release --target wasm32-unknown-unknown, then bundle
open dist/life3d.html     # self-contained: the wasm is embedded, no server needed
```

Requires a Rust toolchain with the `wasm32-unknown-unknown` target
(`rustup target add wasm32-unknown-unknown`) and Python 3. The core has no
dependencies.

## Controls

| Input | Action |
| --- | --- |
| Drag (left) | Orbit the camera |
| Right-drag | Pan |
| Wheel | Zoom |
| Click (left) | Add a brush of cells at the cursor |
| Click (right) | Remove cells at the cursor |
| Draw mode (`D`) | Left-hold paints, right-hold erases, Alt/Shift-drag still orbits |
| `Space` | Play / pause |
| `S` or `→` | Step one generation |
| `R` | New random seed |
| `C` | Clear |
| `A` | Toggle auto-orbit |
| `H` | Hide the panel |

The translucent cube under the cursor is where a click adds cells (cyan) and,
over a live cell, which one a right-click removes (red).

## Rules

Rules use Life-like B/S notation over the 26 Moore neighbours. `B6/S567` means a
dead cell with 6 live neighbours is born, and a live cell with 5, 6 or 7 survives.
Counts above 9 are comma-separated, for example `B10,11/S12-14`. The presets are
`5766` (`B6/S567`) and `4555` (`B5/S45`). Type any rule into the box, or use the
dice button for a random one.

## Layout

- `src/sim.rs`: the core. Padded toroidal grid, separable neighbour counting,
  naive reference stepper, voxel picking (Amanatides-Woo DDA), render list.
- `src/lib.rs`: the C ABI (`sim_*` exports) used by the page. No wasm-bindgen.
- `examples/bench.rs`: native benchmark (`cargo run --release --example bench`).
- `web/index.html`, `web/app.js`: UI, camera, input and the WebGL2 renderer.
- `build.py`: builds the wasm and inlines it into `dist/life3d.html`.

## Tests and benchmarks

```bash
cargo test --release                      # separable stepper == naive stepper, picking, render list
cargo run --release --example bench      # throughput per grid size, naive vs separable
```

Numbers and what changed are in the notes at the end of this README.

## Benchmark notes

Native, `cargo run --release --example bench`, on this Mac. Random soup at 30%
fill, warmed up for 20 generations. Rule B6/S567 shown; B5/S45 is within a few percent.

Stepper, separable vs naive (26 explicit loads per cell), same seed:

| n | naive | separable | speed-up |
| --- | --- | --- | --- |
| 32 | 0.216 ms | 0.073 ms | 2.95x |
| 64 | 1.772 ms | 0.473 ms | 3.75x |
| 96 | 5.949 ms | 1.570 ms | 3.79x |

Separable throughput is about 440–580 Mcell/s across sizes.

Render list (`build_instances`, cubes to draw each frame):

| n | scan whole volume (before) | live-cell list (after) | speed-up |
| --- | --- | --- | --- |
| 96 | 0.41 ms | 0.04 ms | ~9x |
| 160 | 1.89 ms | 0.21 ms | ~9x |

The step itself is unchanged by that change. The browser build runs the step
about 2x slower than native (roughly 3.2 ms at 96³ in wasm); I did not chase that
gap.

Default rule: a search over about 1,500 random B/S rules at 48³ found that the
classic 5766 and 4555 rules collapse to still lifes from random starts. Most others
either die out or fill the box. `B5/S6789` seeded as a shell at 20% density
grows from about 7% to about 25% over 300 generations at 96³ and keeps changing.
