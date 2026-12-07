//! Native benchmark for the simulation core.
//!
//!     cargo run --release --example bench
//!
//! Prints step throughput for several grid sizes and rules, the cost of building
//! the render list, and the speed-up of the separable stepper over the naive one.

use life3d::sim::{Sim, DEFAULT_BIRTH, DEFAULT_SURVIVE, SHAPE_SOUP};
use std::hint::black_box;
use std::time::Instant;

fn make(n: usize, birth: u32, survive: u32) -> Sim {
    let mut sim = Sim::new(n, 1234);
    sim.set_rule(birth, survive);
    sim.randomize(0.3, SHAPE_SOUP, 1234);
    for _ in 0..20 {
        sim.step(); // get past the random start so we measure a typical state
    }
    sim
}

fn time_steps(sim: &mut Sim, steps: usize, naive: bool) -> f64 {
    let t = Instant::now();
    for _ in 0..steps {
        if naive {
            sim.step_naive();
        } else {
            sim.step();
        }
    }
    black_box(sim.alive());
    t.elapsed().as_secs_f64() / steps as f64
}

fn main() {
    let rules = [
        ("B6/S567 (5766)", DEFAULT_BIRTH, DEFAULT_SURVIVE),
        ("B5/S45 (4555)", 1 << 5, (1 << 4) | (1 << 5)),
    ];

    println!("== separable stepper ==");
    println!(
        "{:>4} {:>16} {:>9} {:>9} {:>11} {:>11} {:>10}",
        "n", "rule", "ms/step", "Mcell/s", "alive", "cubes", "build ms"
    );
    for &n in &[32usize, 64, 96, 128, 160] {
        for &(name, birth, survive) in &rules {
            let mut sim = make(n, birth, survive);
            let steps = (3_000_000 / (n * n * n)).clamp(4, 60);
            let secs = time_steps(&mut sim, steps, false);

            let alive = sim.alive();
            let reps = 20;
            let t = Instant::now();
            let mut cubes = 0;
            for _ in 0..reps {
                cubes = black_box(sim.build_instances(0.5));
            }
            let build_ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;

            let cells = (n * n * n) as f64;
            println!(
                "{:>4} {:>16} {:>9.3} {:>9.1} {:>11} {:>11} {:>10.3}",
                n,
                name,
                secs * 1e3,
                cells / secs / 1e6,
                alive,
                cubes,
                build_ms
            );
        }
    }

    println!("\n== separable vs naive (same seed, same generations) ==");
    for &n in &[32usize, 64, 96] {
        let (_, birth, survive) = rules[0];
        let mut fast = make(n, birth, survive);
        let mut slow = make(n, birth, survive);
        let steps = (3_000_000 / (n * n * n)).clamp(4, 40);
        let t_fast = time_steps(&mut fast, steps, false);
        let t_slow = time_steps(&mut slow, steps, true);
        println!(
            "n={:>3}: naive {:>8.3} ms  separable {:>8.3} ms  speed-up {:>5.2}x",
            n,
            t_slow * 1e3,
            t_fast * 1e3,
            t_slow / t_fast
        );
    }
}
