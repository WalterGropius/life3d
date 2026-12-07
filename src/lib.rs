//! 3D Life. `sim` is the pure-Rust core. The `sim_*` functions below form a
//! small C ABI so the browser can drive the simulation through WebAssembly
//! without wasm-bindgen or any JavaScript glue beyond `WebAssembly.instantiate`.
//!
//! Handles are `u32` values holding a `Box<Sim>` pointer. Every handle must be
//! created by `sim_new` and released once by `sim_free`.

pub mod sim;

use sim::Sim;

#[inline]
fn sim_mut<'a>(handle: u32) -> &'a mut Sim {
    // SAFETY: the JS side only passes handles returned by `sim_new` that have not
    // been freed, and the module is single-threaded.
    unsafe { &mut *(handle as usize as *mut Sim) }
}

#[no_mangle]
pub extern "C" fn sim_new(n: u32, seed: u32) -> u32 {
    let boxed = Box::new(Sim::new(n as usize, seed as u64));
    Box::into_raw(boxed) as usize as u32
}

#[no_mangle]
pub extern "C" fn sim_free(handle: u32) {
    // SAFETY: see `sim_mut`. Ownership returns to Rust here.
    unsafe { drop(Box::from_raw(handle as usize as *mut Sim)) }
}

#[no_mangle]
pub extern "C" fn sim_size(handle: u32) -> u32 {
    sim_mut(handle).size() as u32
}

#[no_mangle]
pub extern "C" fn sim_set_rule(handle: u32, birth: u32, survive: u32) {
    sim_mut(handle).set_rule(birth, survive);
}

#[no_mangle]
pub extern "C" fn sim_step(handle: u32) {
    sim_mut(handle).step();
}

#[no_mangle]
pub extern "C" fn sim_randomize(handle: u32, density: f32, shape: u32, seed: u32) {
    sim_mut(handle).randomize(density, shape, seed as u64);
}

#[no_mangle]
pub extern "C" fn sim_clear(handle: u32) {
    sim_mut(handle).clear();
}

#[no_mangle]
pub extern "C" fn sim_paint(handle: u32, lin: i32, radius: u32, on: u32) {
    if lin >= 0 {
        sim_mut(handle).paint(lin as usize, radius, on != 0);
    }
}

#[no_mangle]
pub extern "C" fn sim_pick(handle: u32, ox: f32, oy: f32, oz: f32, dx: f32, dy: f32, dz: f32) {
    sim_mut(handle).pick([ox, oy, oz], [dx, dy, dz]);
}

#[no_mangle]
pub extern "C" fn sim_pick_hit(handle: u32) -> i32 {
    sim_mut(handle).pick_hit
}

#[no_mangle]
pub extern "C" fn sim_pick_place(handle: u32) -> i32 {
    sim_mut(handle).pick_place
}

#[no_mangle]
pub extern "C" fn sim_build(handle: u32, t: f32) -> u32 {
    sim_mut(handle).build_instances(t) as u32
}

#[no_mangle]
pub extern "C" fn sim_instances_ptr(handle: u32) -> u32 {
    sim_mut(handle).instances_ptr() as usize as u32
}

#[no_mangle]
pub extern "C" fn sim_alive(handle: u32) -> u32 {
    sim_mut(handle).alive() as u32
}

#[no_mangle]
pub extern "C" fn sim_generation(handle: u32) -> u32 {
    sim_mut(handle).generation()
}
