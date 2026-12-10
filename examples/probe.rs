//! Check how preset rules behave when seeded the way the web page seeds them.
//! cargo run --release --example probe
use life3d::nd::{NdSim, SHAPE_SOUP};

fn main() {
    let cases: &[(usize, usize, bool, &[(u32, u32)], &[(u32, u32)])] = &[
        (4, 24, false, &[(9, 18)], &[(23, 39)]), (4, 24, false, &[(24, 26)], &[(25, 38)]), (4, 24, false, &[(12, 13)], &[(17, 31)]),
        (5, 12, false, &[(37, 43)], &[(42, 67)]), (5, 12, false, &[(68, 84)], &[(95, 150)]),
        (6, 8, false, &[(65, 91)], &[(200, 368)]), (6, 8, false, &[(63, 122)], &[(128, 221)]),
        (2, 96, true, &[(2, 4)], &[(2, 2)]), (3, 96, true, &[(3, 4)], &[(2, 3)]), (4, 24, true, &[(1, 1)], &[(1, 2)]),
        (5, 12, true, &[(1, 1)], &[(1, 2)]), (6, 8, true, &[(1, 2)], &[(1, 3)]), (7, 6, true, &[(2, 2)], &[(0, 1)]),
        (8, 5, true, &[(3, 4)], &[(5, 9)]), (9, 4, true, &[(6, 6)], &[(2, 8)]), (10, 4, true, &[(1, 3)], &[(6, 10)]),
        (11, 4, true, &[(1, 2)], &[(5, 11)]),
    ];
    for &(d, n, vn, b, s) in cases {
        let mut sim = NdSim::new(d, n, 3);
        sim.set_von_neumann(vn);
        sim.set_rule_ranges(b, s);
        sim.randomize(0.2, SHAPE_SOUP, 7);
        let mut prev = sim.cur.clone();
        let mut line = String::new();
        for g in 0..60 {
            sim.step();
            if g % 10 == 9 {
                let ch = sim.cur.iter().zip(&prev).filter(|(a, b)| (**a != 0) != (**b != 0)).count();
                line += &format!(" {:.2}/{:.2}", sim.alive() as f64 / sim.len() as f64, ch as f64 / sim.len() as f64);
            }
            prev = sim.cur.clone();
        }
        println!("{d}D{} B{:?}/S{:?}:{line}", if vn { "v" } else { "m" }, b, s);
    }
}
