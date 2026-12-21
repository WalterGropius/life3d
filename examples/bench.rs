//! Native benchmark: step time per dimension, plus the display update (flow
//! field and draw list) that follows each step in the page.
//!
//!     cargo run --release --example bench

use life3d::display::{Display, VIEW_DIRECT, VIEW_HISTORY, VIEW_SHADOW, VIEW_UNFOLD};
use life3d::hyper::HyperSim;
use life3d::nd::{moore, NdSim, SHAPE_SOUP};
use std::time::Instant;

fn time<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    let t = Instant::now();
    for _ in 0..reps {
        f();
    }
    t.elapsed().as_secs_f64() * 1000.0 / reps as f64
}

fn main() {
    println!("{:>3} {:>5} {:>9} {:>9} {:>10} {:>10}  view", "D", "n", "cells", "step ms", "display ms", "Mcell/s");
    let cases: &[(usize, usize, u32)] = &[
        (1, 1024, VIEW_HISTORY),
        (2, 160, VIEW_HISTORY),
        (3, 96, VIEW_DIRECT),
        (3, 160, VIEW_DIRECT),
        (4, 24, VIEW_SHADOW),
        (4, 24, VIEW_UNFOLD),
        (5, 12, VIEW_SHADOW),
        (6, 8, VIEW_SHADOW),
        (7, 6, VIEW_SHADOW),
        (8, 5, VIEW_SHADOW),
        (9, 4, VIEW_SHADOW),
        (10, 4, VIEW_SHADOW),
        (11, 4, VIEW_SHADOW),
        (11, 4, VIEW_UNFOLD),
    ];
    for &(d, n, view) in cases {
        let mut sim = NdSim::new(d, n, 1);
        let k = moore(d) as u32;
        sim.set_rule_ranges(&[(k * 3 / 13, k * 4 / 13)], &[(k * 2 / 13, k * 5 / 13)]);
        sim.randomize(0.3, SHAPE_SOUP, 2);
        let mut disp = Display::new(&sim, view, 96);
        let reps = (40_000_000 / sim.len()).clamp(8, 200);
        for _ in 0..3 {
            sim.step();
        }
        // Alternate, so that every display update sees a changed grid as it does in the page.
        let (mut step, mut show) = (0.0, 0.0);
        for _ in 0..reps {
            step += time(1, || sim.step()) / reps as f64;
            show += time(1, || disp.update(&sim, true)) / reps as f64;
        }
        let name = ["direct", "history", "slice", "shadow", "unfold"][view as usize];
        println!(
            "{:>3} {:>5} {:>9} {:>9.3} {:>10.3} {:>10.0}  {name}",
            d,
            n,
            sim.len(),
            step,
            show,
            sim.len() as f64 / step / 1000.0
        );
    }
    for cap in [12_000, 30_000, 60_000] {
        let t = Instant::now();
        let mut h = HyperSim::new(cap, 1);
        let build = t.elapsed().as_secs_f64() * 1000.0;
        let k = h.slots() as u32;
        h.set_rule_ranges(&[(k / 5, k / 4)], &[(k / 8, k / 3)]);
        h.randomize(0.3, 99.0, 3);
        let step = time(20, || {
            h.step();
            h.refresh();
        });
        println!("H3 cap {cap}: build {build:.0} ms, step + flow + draw list {step:.2} ms ({} usable cells)", h.interior());
    }
}
