//! Search for lively rules: random birth/survival intervals (as fractions of the
//! neighbourhood), run from a random soup, keep the rules that neither die nor
//! freeze nor boil.
//!
//!     cargo run --release --example search -- 4 5 6      # dimensions to search (Moore)
//!     cargo run --release --example search -- v7 v8      # von Neumann neighbourhood
//!     cargo run --release --example search -- h          # hyperbolic, all 110 neighbours
//!     cargo run --release --example search -- hf         # hyperbolic, 6 face neighbours
//!
//! Score: the change over two generations (which ignores blinkers) should sit
//! near 8% of cells, and the live fraction near 20%, measured over the last
//! generations of the run and averaged over two seeds.

use life3d::hyper::HyperSim;
use life3d::nd::{NdSim, Rng, SHAPE_SOUP};
use std::sync::{Arc, Mutex};

fn side(d: usize) -> usize {
    [0, 256, 64, 40, 20, 10, 7, 5, 4, 4, 4, 4][d]
}

trait Life {
    fn k(&self) -> u32;
    fn rule(&mut self, b: (u32, u32), s: (u32, u32));
    fn seed(&mut self, density: f32, seed: u64);
    fn step(&mut self);
    fn occ(&self) -> Vec<bool>;
    fn cells(&self) -> usize;
}

struct Nd(NdSim);
impl Life for Nd {
    fn k(&self) -> u32 {
        self.0.neighbours() as u32
    }
    fn rule(&mut self, b: (u32, u32), s: (u32, u32)) {
        self.0.set_rule_ranges(&[b], &[s]);
    }
    fn seed(&mut self, density: f32, seed: u64) {
        self.0.randomize(density, SHAPE_SOUP, seed);
    }
    fn step(&mut self) {
        self.0.step();
    }
    fn occ(&self) -> Vec<bool> {
        self.0.cur.iter().map(|&c| c != 0).collect()
    }
    fn cells(&self) -> usize {
        self.0.len()
    }
}

struct Hy(HyperSim);
impl Life for Hy {
    fn k(&self) -> u32 {
        self.0.rule_slots() as u32
    }
    fn rule(&mut self, b: (u32, u32), s: (u32, u32)) {
        self.0.set_rule_ranges(&[b], &[s]);
    }
    fn seed(&mut self, density: f32, seed: u64) {
        self.0.randomize(density, 99.0, seed);
    }
    fn step(&mut self) {
        self.0.step();
    }
    fn occ(&self) -> Vec<bool> {
        self.0.cur.iter().map(|&c| c != 0).collect()
    }
    fn cells(&self) -> usize {
        self.0.interior()
    }
}

fn evaluate(life: &mut dyn Life, b: (u32, u32), s: (u32, u32), gens: usize) -> Option<(f64, f64, f64)> {
    life.rule(b, s);
    let mut total = (0.0, 0.0);
    for seed in 0..2u64 {
        life.seed(0.3, 11 + seed);
        let n = life.cells() as f64;
        let mut hist: Vec<Vec<bool>> = vec![life.occ()];
        let (mut a_sum, mut e_sum, mut cnt) = (0.0, 0.0, 0.0);
        for g in 0..gens {
            life.step();
            let o = life.occ();
            let alive = o.iter().filter(|&&x| x).count() as f64 / n;
            if g > 8 && (alive < 0.005 || alive > 0.85) {
                return None;
            }
            if g + 20 >= gens && hist.len() >= 2 {
                let two = &hist[hist.len() - 2];
                let e = o.iter().zip(two).filter(|(a, b)| a != b).count() as f64 / n;
                a_sum += alive;
                e_sum += e;
                cnt += 1.0;
            }
            hist.push(o);
            if hist.len() > 3 {
                hist.remove(0);
            }
        }
        let (a, e) = (a_sum / cnt, e_sum / cnt);
        if !(0.02..=0.6).contains(&a) || !(0.005..=0.4).contains(&e) {
            return None;
        }
        total.0 += a / 2.0;
        total.1 += e / 2.0;
    }
    let (a, e) = total;
    let score = -(e / 0.08).ln().abs() - 0.5 * (a / 0.2).ln().abs();
    Some((score, a, e))
}

fn fmt_range(r: (u32, u32), k: u32) -> String {
    let f = |c: u32| c as f64 / k as f64;
    if r.0 == r.1 {
        format!("{}", r.0)
    } else {
        format!("{}-{} (.{:02.0}-.{:02.0})", r.0, r.1, f(r.0) * 100.0, f(r.1) * 100.0)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let trials: usize = std::env::var("TRIALS").ok().and_then(|v| v.parse().ok()).unwrap_or(160);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    for arg in args {
        let make: Arc<dyn Fn() -> Box<dyn Life> + Send + Sync> = match arg.as_str() {
            "h" | "hf" => {
                let faces = arg == "hf";
                Arc::new(move || {
                    let mut h = HyperSim::new(30000, 1);
                    h.set_neighbourhood(faces);
                    Box::new(Hy(h)) as Box<dyn Life>
                })
            }
            d => {
                let vn = d.starts_with('v');
                let d: usize = d.trim_start_matches('v').parse().expect("dimension, vN, h or hf");
                Arc::new(move || {
                    let mut s = NdSim::new(d, side(d), 1);
                    s.set_von_neumann(vn);
                    Box::new(Nd(s)) as Box<dyn Life>
                })
            }
        };
        let k = make().k();
        let gens = if k > 50_000 { 50 } else { 90 };
        let results = Arc::new(Mutex::new(Vec::new()));
        let next = Arc::new(Mutex::new(0usize));
        let t0 = std::time::Instant::now();
        let mut handles = Vec::new();
        for t in 0..threads {
            let (make, results, next) = (make.clone(), results.clone(), next.clone());
            handles.push(std::thread::spawn(move || {
                let mut life = make();
                let mut rng = Rng::new(1000 + t as u64);
                loop {
                    {
                        let mut n = next.lock().unwrap();
                        if *n >= trials {
                            break;
                        }
                        *n += 1;
                    }
                    let kf = k as f32;
                    let frac = |rng: &mut Rng, lo: f32, hi: f32| lo + (hi - lo) * rng.next_f32();
                    let small = k <= 30;
                    let (b, s) = if small {
                        let b0 = 1 + rng.below((k as usize / 2).max(1)) as u32;
                        let b1 = b0 + rng.below(3) as u32;
                        let s0 = rng.below(k as usize / 2 + 1) as u32;
                        let s1 = s0 + rng.below(k as usize / 3 + 1) as u32;
                        ((b0, b1.min(k)), (s0, s1.min(k)))
                    } else {
                        // Widths are log-uniform: with thousands of neighbours the counts
                        // cluster tightly, and only narrow windows keep things local.
                        let bl = frac(&mut rng, 0.08, 0.45);
                        let bw = 0.12 * (0.002f32 / 0.12).powf(rng.next_f32());
                        let sl = frac(&mut rng, 0.02, 0.45);
                        let sw = 0.35 * (0.004f32 / 0.35).powf(rng.next_f32());
                        let c = |f: f32| ((f * kf).round() as u32).clamp(1, k);
                        ((c(bl), c(bl + bw)), (c(sl), c(sl + sw)))
                    };
                    if let Some(r) = evaluate(life.as_mut(), b, s, gens) {
                        results.lock().unwrap().push((r, b, s));
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let mut res = results.lock().unwrap().clone();
        res.sort_by(|a, b| b.0 .0.partial_cmp(&a.0 .0).unwrap());
        println!("== {arg}: k = {k}, {} of {trials} survived, {:.0?}", res.len(), t0.elapsed());
        for ((score, a, e), b, s) in res.iter().take(6) {
            println!(
                "  B{} / S{}   alive {:.2}  change2 {:.3}  score {:.2}",
                fmt_range(*b, k),
                fmt_range(*s, k),
                a,
                e,
                score
            );
        }
    }
}
