//! N-D Life. `nd` is the D-dimensional engine (1..=11 axes), `display` turns its
//! state into cubes and a flow field, `hyper` is Life on the {4,3,5} honeycomb
//! in hyperbolic space. The `nd_*` and `hy_*` functions below are a small C ABI
//! so the page can drive everything through WebAssembly without wasm-bindgen.
//!
//! Handles are `u32` values holding a `Box` pointer. Every handle must be
//! created by its `*_new` and released once by its `*_free`. Small arguments
//! that don't fit in a call (rule ranges, coordinates) go through `scratch`.

pub mod display;
pub mod hyper;
pub mod nd;

use display::Display;
use hyper::HyperSim;
use nd::{NdSim, MAX_DIM};

static mut SCRATCH: [u32; 256] = [0; 256];

fn scratch() -> &'static mut [u32; 256] {
    // SAFETY: the module is single-threaded and the page never holds a reference across calls.
    unsafe { &mut *std::ptr::addr_of_mut!(SCRATCH) }
}

/// 256 u32 of scratch space shared by the calls that take arrays.
#[no_mangle]
pub extern "C" fn scratch_ptr() -> u32 {
    scratch().as_ptr() as usize as u32
}

/// Rule ranges from scratch: `nb` birth pairs then `ns` survival pairs, each [lo, hi].
fn ranges(nb: u32, ns: u32) -> (Vec<(u32, u32)>, Vec<(u32, u32)>) {
    let s = scratch();
    let pair = |k: usize| (s[2 * k], s[2 * k + 1]);
    let nb = (nb as usize).min(s.len() / 2);
    let ns = (ns as usize).min(s.len() / 2 - nb);
    ((0..nb).map(pair).collect(), (nb..nb + ns).map(pair).collect())
}

// ---------------------------------------------------------------- N-D

pub struct NdWorld {
    sim: NdSim,
    disp: Display,
}

#[inline]
fn nd<'a>(h: u32) -> &'a mut NdWorld {
    // SAFETY: the page only passes live handles from `nd_new`; single-threaded.
    unsafe { &mut *(h as usize as *mut NdWorld) }
}

#[no_mangle]
pub extern "C" fn nd_max_side(d: u32) -> u32 {
    nd::max_side(d as usize) as u32
}

/// `view` is display::VIEW_* (only used from 4D up); `depth` is the history depth for 1D and 2D.
#[no_mangle]
pub extern "C" fn nd_new(d: u32, n: u32, view: u32, depth: u32, seed: u32) -> u32 {
    let sim = NdSim::new(d as usize, n as usize, seed as u64);
    let disp = Display::new(&sim, view, depth as usize);
    Box::into_raw(Box::new(NdWorld { sim, disp })) as usize as u32
}

#[no_mangle]
pub extern "C" fn nd_free(h: u32) {
    // SAFETY: see `nd`. Ownership returns to Rust here.
    unsafe { drop(Box::from_raw(h as usize as *mut NdWorld)) }
}

#[no_mangle]
pub extern "C" fn nd_dim(h: u32) -> u32 {
    nd(h).sim.dim() as u32
}
#[no_mangle]
pub extern "C" fn nd_side(h: u32) -> u32 {
    nd(h).sim.side() as u32
}
#[no_mangle]
pub extern "C" fn nd_view(h: u32) -> u32 {
    nd(h).disp.view
}
#[no_mangle]
pub extern "C" fn nd_disp_dim(h: u32, axis: u32) -> u32 {
    nd(h).disp.dims[axis.min(2) as usize] as u32
}
#[no_mangle]
pub extern "C" fn nd_flow_scale(h: u32) -> u32 {
    nd(h).disp.flow_scale() as u32
}
#[no_mangle]
pub extern "C" fn nd_flow_dim(h: u32, axis: u32) -> u32 {
    nd(h).disp.flow_dims()[axis.min(2) as usize] as u32
}
#[no_mangle]
pub extern "C" fn nd_vel_ptr(h: u32, axis: u32) -> u32 {
    nd(h).disp.vel[axis.min(2) as usize].as_ptr() as usize as u32
}
#[no_mangle]
pub extern "C" fn nd_vol_ptr(h: u32) -> u32 {
    nd(h).disp.vol().as_ptr() as usize as u32
}
#[no_mangle]
pub extern "C" fn nd_cells(h: u32) -> u32 {
    nd(h).sim.len() as u32
}
#[no_mangle]
pub extern "C" fn nd_alive(h: u32) -> u32 {
    nd(h).sim.alive() as u32
}
#[no_mangle]
pub extern "C" fn nd_generation(h: u32) -> u32 {
    nd(h).sim.generation()
}

/// 1: von Neumann (2D neighbours), 0: Moore (3^D - 1).
#[no_mangle]
pub extern "C" fn nd_set_von_neumann(h: u32, on: u32) {
    nd(h).sim.set_von_neumann(on != 0);
}
#[no_mangle]
pub extern "C" fn nd_neighbours(h: u32) -> u32 {
    nd(h).sim.neighbours() as u32
}

#[no_mangle]
pub extern "C" fn nd_set_rule(h: u32, nb: u32, ns: u32) {
    let (b, s) = ranges(nb, ns);
    nd(h).sim.set_rule_ranges(&b, &s);
}

#[no_mangle]
pub extern "C" fn nd_step(h: u32) {
    let w = nd(h);
    w.sim.step();
    w.disp.absorb(&w.sim, true);
}

#[no_mangle]
pub extern "C" fn nd_randomize(h: u32, density: f32, shape: u32, seed: u32) {
    let w = nd(h);
    w.sim.randomize(density, shape, seed as u64);
    w.disp.reset(&w.sim);
}

#[no_mangle]
pub extern "C" fn nd_clear(h: u32) {
    let w = nd(h);
    w.sim.clear();
    w.disp.reset(&w.sim);
}

#[no_mangle]
pub extern "C" fn nd_set_slice(h: u32, axis: u32, value: u32) {
    let w = nd(h);
    let a = axis as usize;
    if (3..MAX_DIM).contains(&a) {
        w.disp.set_slice(&w.sim, a, value as usize);
    }
}

/// Paint around a display voxel (`on` 1) or erase (`on` 0). `all_hidden`: cover
/// every hidden coordinate (shadow view), otherwise only the voxel's own.
#[no_mangle]
pub extern "C" fn nd_paint(h: u32, lin: i32, radius: u32, on: u32, all_hidden: u32, fill: f32) {
    let w = nd(h);
    let mut c = [0usize; MAX_DIM];
    if lin >= 0 && w.disp.sim_coord(lin as usize, &mut c) {
        w.sim.paint(&c[..w.sim.dim()], radius, on != 0, all_hidden != 0, fill);
        w.disp.absorb(&w.sim, false);
    }
}

/// Paint around the sim coordinates in scratch[0..d].
#[no_mangle]
pub extern "C" fn nd_paint_coord(h: u32, radius: u32, on: u32, all_hidden: u32, fill: f32) {
    let w = nd(h);
    let d = w.sim.dim();
    let c: Vec<usize> = scratch()[..d].iter().map(|&v| v as usize).collect();
    w.sim.paint(&c, radius, on != 0, all_hidden != 0, fill);
    w.disp.absorb(&w.sim, false);
}

/// Random sim coordinates into scratch[0..d].
#[no_mangle]
pub extern "C" fn nd_random_coord(h: u32) {
    let w = nd(h);
    let mut c = [0usize; MAX_DIM];
    w.sim.random_coord(&mut c);
    for (s, v) in scratch().iter_mut().zip(c) {
        *s = v as u32;
    }
}

#[no_mangle]
pub extern "C" fn nd_sparks(h: u32, count: u32) {
    let w = nd(h);
    w.sim.sparks(count as usize);
    w.disp.absorb(&w.sim, false);
}

#[no_mangle]
pub extern "C" fn nd_pick(h: u32, ox: f32, oy: f32, oz: f32, dx: f32, dy: f32, dz: f32) {
    nd(h).disp.pick([ox, oy, oz], [dx, dy, dz]);
}
#[no_mangle]
pub extern "C" fn nd_pick_hit(h: u32) -> i32 {
    nd(h).disp.pick_hit
}
#[no_mangle]
pub extern "C" fn nd_pick_place(h: u32) -> i32 {
    nd(h).disp.pick_place
}

/// The world with its draw list and haze up to date: steps and edits leave that to the readers below.
fn drawn<'a>(h: u32) -> &'a mut Display {
    let d = &mut nd(h).disp;
    d.refresh();
    d
}
#[no_mangle]
pub extern "C" fn nd_inst_ptr(h: u32) -> u32 {
    drawn(h).inst.as_ptr() as usize as u32
}
#[no_mangle]
pub extern "C" fn nd_n_live(h: u32) -> u32 {
    drawn(h).n_live as u32
}
#[no_mangle]
pub extern "C" fn nd_n_dying(h: u32) -> u32 {
    drawn(h).n_dying as u32
}
#[no_mangle]
pub extern "C" fn nd_haze_ptr(h: u32) -> u32 {
    drawn(h).haze.as_ptr() as usize as u32
}
#[no_mangle]
pub extern "C" fn nd_haze_len(h: u32) -> u32 {
    (drawn(h).haze.len() / 2) as u32
}

// ---------------------------------------------------------------- hyperbolic

#[inline]
fn hy<'a>(h: u32) -> &'a mut HyperSim {
    // SAFETY: the page only passes live handles from `hy_new`; single-threaded.
    unsafe { &mut *(h as usize as *mut HyperSim) }
}

#[no_mangle]
pub extern "C" fn hy_new(cap: u32, seed: u32) -> u32 {
    Box::into_raw(Box::new(HyperSim::new(cap as usize, seed as u64))) as usize as u32
}
#[no_mangle]
pub extern "C" fn hy_free(h: u32) {
    // SAFETY: see `hy`. Ownership returns to Rust here.
    unsafe { drop(Box::from_raw(h as usize as *mut HyperSim)) }
}
#[no_mangle]
pub extern "C" fn hy_cells(h: u32) -> u32 {
    hy(h).len() as u32
}
#[no_mangle]
pub extern "C" fn hy_interior(h: u32) -> u32 {
    hy(h).interior() as u32
}
#[no_mangle]
pub extern "C" fn hy_slots(h: u32) -> u32 {
    hy(h).slots() as u32
}
#[no_mangle]
pub extern "C" fn hy_rule_slots(h: u32) -> u32 {
    hy(h).rule_slots() as u32
}
#[no_mangle]
pub extern "C" fn hy_corner_klein() -> f64 {
    hyper::corner_klein()
}
#[no_mangle]
pub extern "C" fn hy_inradius() -> f64 {
    hyper::inradius()
}
/// Column-major f32 matrices, 16 per cell.
#[no_mangle]
pub extern "C" fn hy_mats_ptr(h: u32) -> u32 {
    hy(h).mats32.as_ptr() as usize as u32
}
#[no_mangle]
pub extern "C" fn hy_void_ptr(h: u32) -> u32 {
    hy(h).hc.void.as_ptr() as usize as u32
}
#[no_mangle]
pub extern "C" fn hy_cur_ptr(h: u32) -> u32 {
    hy(h).cur.as_ptr() as usize as u32
}
#[no_mangle]
pub extern "C" fn hy_alive(h: u32) -> u32 {
    hy(h).alive() as u32
}
#[no_mangle]
pub extern "C" fn hy_generation(h: u32) -> u32 {
    hy(h).generation()
}
#[no_mangle]
pub extern "C" fn hy_faces_only(h: u32, on: u32) {
    hy(h).set_neighbourhood(on != 0);
}
#[no_mangle]
pub extern "C" fn hy_set_rule(h: u32, nb: u32, ns: u32) {
    let (b, s) = ranges(nb, ns);
    hy(h).set_rule_ranges(&b, &s);
}
#[no_mangle]
pub extern "C" fn hy_step(h: u32) {
    hy(h).step();
}
#[no_mangle]
pub extern "C" fn hy_randomize(h: u32, density: f32, radius: f32, seed: u32) {
    hy(h).randomize(density, radius, seed as u64);
}
#[no_mangle]
pub extern "C" fn hy_clear(h: u32) {
    hy(h).clear();
}
#[no_mangle]
pub extern "C" fn hy_paint(h: u32, cell: i32, radius: u32, on: u32, fill: f32) {
    if cell >= 0 {
        hy(h).paint(cell as usize, radius, on != 0, fill);
    }
}
#[no_mangle]
pub extern "C" fn hy_sparks(h: u32, count: u32) {
    hy(h).sparks(count as usize);
}
#[no_mangle]
pub extern "C" fn hy_random_cell(h: u32) -> u32 {
    hy(h).random_cell() as u32
}
#[no_mangle]
pub extern "C" fn hy_nearest(h: u32, x: f64, y: f64, z: f64, t: f64) -> u32 {
    hy(h).hc.nearest(&[x, y, z, t]) as u32
}
#[no_mangle]
pub extern "C" fn hy_recenter(h: u32, k: u32) {
    hy(h).recenter(k as usize);
}
/// Row-major f64 matrix of cell k (valid until the next call).
#[no_mangle]
pub extern "C" fn hy_mat64_ptr(h: u32, k: u32) -> u32 {
    let s = hy(h);
    s.load_mat(k as usize);
    s.mat64.as_ptr() as usize as u32
}
/// The honeycomb with its draw list and haze up to date.
fn hy_drawn<'a>(h: u32) -> &'a mut HyperSim {
    let s = hy(h);
    s.refresh();
    s
}
#[no_mangle]
pub extern "C" fn hy_inst_ptr(h: u32) -> u32 {
    hy_drawn(h).inst.as_ptr() as usize as u32
}
#[no_mangle]
pub extern "C" fn hy_n_live(h: u32) -> u32 {
    hy_drawn(h).n_live as u32
}
#[no_mangle]
pub extern "C" fn hy_n_dying(h: u32) -> u32 {
    hy_drawn(h).n_dying as u32
}
#[no_mangle]
pub extern "C" fn hy_haze_ptr(h: u32) -> u32 {
    hy_drawn(h).haze.as_ptr() as usize as u32
}
#[no_mangle]
pub extern "C" fn hy_haze_len(h: u32) -> u32 {
    (hy_drawn(h).haze.len() / 2) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_rules_keep_their_survival_ranges() {
        // The page allows 120 ranges in all, however they are split between birth and survival.
        let s = scratch();
        for k in 0..80 {
            s[2 * k] = k as u32;
            s[2 * k + 1] = k as u32;
        }
        let (b, sv) = ranges(70, 10);
        assert_eq!(b.len(), 70);
        assert_eq!(sv, (70..80).map(|k| (k, k)).collect::<Vec<_>>());
    }
}
