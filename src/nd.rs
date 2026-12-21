//! Life-like cellular automaton on a D-dimensional torus, D = 1..=11.
//!
//! Two neighbourhoods:
//! * Moore: the 3^D - 1 cells of the surrounding box (2 in 1D, 8 in 2D, 26 in
//!   3D, ... 177146 in 11D). The box sum is separable: one cyclic 3-sum along
//!   each axis in turn, so a step costs about D adds per cell whatever the
//!   neighbourhood size.
//! * von Neumann: the 2D cells one step along a single axis. In high
//!   dimensions the Moore box averages over so many cells that every cell sees
//!   nearly the same count and the rule acts on the whole grid at once; the
//!   von Neumann count stays local.
//!
//! `step_naive` keeps the one-load-per-neighbour version as the reference for tests.
//!
//! Layout: every axis has the same length `n`, axis 0 is the fastest, so the
//! linear index of (c0, c1, ..) is c0 + n*c1 + n^2*c2 + ... The first three
//! axes are the ones the renderer shows directly; the others are "hidden".
//!
//! A cell byte is 0 when dead, or its age (1 = born on the last step) when
//! alive, saturating at 255.

pub const MAX_DIM: usize = 11;
/// Largest number of cells (n^D). Matches the 22-bit index the renderer packs.
pub const MAX_CELLS: usize = 1 << 22;

/// Small deterministic PRNG (splitmix64). No dependencies, same output everywhere.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0)
    }

    #[inline]
    pub fn below(&mut self, k: usize) -> usize {
        (((self.next_u64() >> 32) * k as u64) >> 32) as usize
    }
}

pub const SHAPE_BALL: u32 = 0;
pub const SHAPE_SOUP: u32 = 1;
pub const SHAPE_SHELL: u32 = 2;

/// Number of neighbours in the Moore box: 3^d - 1.
pub fn moore(d: usize) -> usize {
    3usize.pow(d as u32) - 1
}

/// Number of neighbours in the von Neumann neighbourhood: 2d.
pub fn von_neumann(d: usize) -> usize {
    2 * d
}

/// Largest side length with n^d <= MAX_CELLS (and at least 3, the smallest
/// torus on which the -1 and +1 neighbours along an axis are different cells).
pub fn max_side(d: usize) -> usize {
    let d = d.clamp(1, MAX_DIM);
    let mut n = 3usize;
    while (n + 1).checked_pow(d as u32).map_or(false, |v| v <= MAX_CELLS) {
        n += 1;
    }
    n
}

/// Neighbour sums are u16 up to 10D (3^10 = 59049) and u32 in 11D.
enum Sums {
    U16(Vec<u16>, Vec<u16>),
    U32(Vec<u32>, Vec<u32>),
}

/// One cyclic 3-sum along an axis of length `n` and stride `s`:
/// dst[.., k, ..] = src[.., k-1, ..] + src[.., k, ..] + src[.., k+1, ..].
fn axis_pass<T: Copy + core::ops::Add<Output = T>>(src: &[T], dst: &mut [T], n: usize, s: usize) {
    let block = n * s;
    if s == 1 {
        for (row, out) in src.chunks_exact(n).zip(dst.chunks_exact_mut(n)) {
            out[0] = row[n - 1] + row[0] + row[1];
            for k in 1..n - 1 {
                out[k] = row[k - 1] + row[k] + row[k + 1];
            }
            out[n - 1] = row[n - 2] + row[n - 1] + row[0];
        }
        return;
    }
    for (sb, db) in src.chunks_exact(block).zip(dst.chunks_exact_mut(block)) {
        for k in 0..n {
            let km = if k == 0 { n - 1 } else { k - 1 };
            let kp = if k == n - 1 { 0 } else { k + 1 };
            let a = &sb[km * s..km * s + s];
            let b = &sb[k * s..k * s + s];
            let c = &sb[kp * s..kp * s + s];
            let o = &mut db[k * s..k * s + s];
            for (((o, &a), &b), &c) in o.iter_mut().zip(a).zip(b).zip(c) {
                *o = a + b + c;
            }
        }
    }
}

/// Von Neumann sums: occupancy of the cell plus its 2d axis neighbours.
fn cross_sums<'a, T>(cur: &[u8], a: &'a mut Vec<T>, d: usize, n: usize) -> &'a [T]
where
    T: Copy + core::ops::Add<Output = T> + From<u8>,
{
    for (o, &c) in a.iter_mut().zip(cur) {
        *o = T::from((c != 0) as u8);
    }
    let occ = |c: u8| T::from((c != 0) as u8);
    let mut s = 1;
    for _ in 0..d {
        let block = n * s;
        for (cb, ab) in cur.chunks_exact(block).zip(a.chunks_exact_mut(block)) {
            for k in 0..n {
                let km = if k == 0 { n - 1 } else { k - 1 };
                let kp = if k == n - 1 { 0 } else { k + 1 };
                let (m, p) = (&cb[km * s..km * s + s], &cb[kp * s..kp * s + s]);
                for ((o, &m), &p) in ab[k * s..k * s + s].iter_mut().zip(m).zip(p) {
                    *o = *o + occ(m) + occ(p);
                }
            }
        }
        s *= n;
    }
    a
}

/// Box sums of the occupancy of `cur` over every axis. Returns the buffer that holds the result.
fn box_sums<'a, T>(cur: &[u8], a: &'a mut Vec<T>, b: &'a mut Vec<T>, d: usize, n: usize) -> &'a [T]
where
    T: Copy + core::ops::Add<Output = T> + From<u8>,
{
    for (o, &c) in a.iter_mut().zip(cur) {
        *o = T::from((c != 0) as u8);
    }
    let mut s = 1;
    let mut in_a = true;
    for _ in 0..d {
        if in_a {
            axis_pass(a, b, n, s);
        } else {
            axis_pass(b, a, n, s);
        }
        in_a = !in_a;
        s *= n;
    }
    if in_a {
        a
    } else {
        b
    }
}

pub struct NdSim {
    d: usize,
    n: usize,
    len: usize,
    pub cur: Vec<u8>,
    nxt: Vec<u8>,
    sums: Sums,
    von_neumann: bool,
    /// birth[k] / survive[k]: does a count of k live neighbours trigger the rule? Length 3^d.
    birth: Vec<u8>,
    survive: Vec<u8>,
    /// Both in one table for `step`, indexed by the sum that includes the cell
    /// itself: first the dead half, then the living one. 255 = alive next.
    rule: Vec<u8>,
    alive: usize,
    generation: u32,
    rng: Rng,
}

impl NdSim {
    pub fn new(d: usize, n: usize, seed: u64) -> Self {
        let d = d.clamp(1, MAX_DIM);
        let n = n.clamp(3, max_side(d));
        let len = n.pow(d as u32);
        let sums = if d <= 10 {
            Sums::U16(vec![0; len], vec![0; len])
        } else {
            Sums::U32(vec![0; len], vec![0; len])
        };
        let k = moore(d) + 1;
        NdSim {
            d,
            n,
            len,
            cur: vec![0; len],
            nxt: vec![0; len],
            sums,
            von_neumann: false,
            birth: vec![0; k],
            survive: vec![0; k],
            rule: vec![0; 2 * (k + 1)],
            alive: 0,
            generation: 0,
            rng: Rng::new(seed),
        }
    }

    pub fn dim(&self) -> usize {
        self.d
    }
    pub fn side(&self) -> usize {
        self.n
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn alive(&self) -> usize {
        self.alive
    }
    pub fn generation(&self) -> u32 {
        self.generation
    }
    /// Number of neighbours of a cell in the current neighbourhood.
    pub fn neighbours(&self) -> usize {
        if self.von_neumann {
            von_neumann(self.d)
        } else {
            moore(self.d)
        }
    }
    pub fn set_von_neumann(&mut self, on: bool) {
        self.von_neumann = on;
    }

    /// Rule from inclusive count ranges: `birth` and `survive` are [lo, hi] pairs.
    pub fn set_rule_ranges(&mut self, birth: &[(u32, u32)], survive: &[(u32, u32)]) {
        let k = self.birth.len();
        self.birth.fill(0);
        self.survive.fill(0);
        for (table, ranges) in [(&mut self.birth, birth), (&mut self.survive, survive)] {
            for &(lo, hi) in ranges {
                for c in lo as usize..=(hi as usize).min(k - 1) {
                    table[c] = 1;
                }
            }
        }
        let (dead, live) = self.rule.split_at_mut(k + 1);
        for c in 0..k {
            dead[c] = self.birth[c] * 255;
            live[c + 1] = self.survive[c] * 255;
        }
    }

    pub fn step(&mut self) {
        let (d, n) = (self.d, self.n);
        let (dead, live) = self.rule.split_at(self.rule.len() / 2);
        let cur = &self.cur;
        let nxt = &mut self.nxt;
        let mut alive = 0usize;
        macro_rules! apply {
            ($tot:expr) => {
                for ((o, &c), &t) in nxt.iter_mut().zip(cur.iter()).zip($tot.iter()) {
                    let ok = if c != 0 { live } else { dead }[t as usize];
                    let v = c.saturating_add(1) & ok;
                    alive += (ok != 0) as usize;
                    *o = v;
                }
            };
        }
        match (&mut self.sums, self.von_neumann) {
            (Sums::U16(a, _), true) => {
                let tot = cross_sums(cur, a, d, n);
                apply!(tot);
            }
            (Sums::U32(a, _), true) => {
                let tot = cross_sums(cur, a, d, n);
                apply!(tot);
            }
            (Sums::U16(a, b), false) => {
                let tot = box_sums(cur, a, b, d, n);
                apply!(tot);
            }
            (Sums::U32(a, b), false) => {
                let tot = box_sums(cur, a, b, d, n);
                apply!(tot);
            }
        }
        std::mem::swap(&mut self.cur, &mut self.nxt);
        self.alive = alive;
        self.generation = self.generation.wrapping_add(1);
    }

    /// Reference: the next state of cell `i`, visiting all 3^d - 1 neighbours.
    pub fn naive_next(&self, i: usize) -> u8 {
        let (d, n) = (self.d, self.n);
        let mut coord = [0usize; MAX_DIM];
        let mut r = i;
        for c in coord[..d].iter_mut() {
            *c = r % n;
            r /= n;
        }
        let mut nb = 0usize;
        for m in 0..3usize.pow(d as u32) {
            let mut j = 0usize;
            let mut s = 1usize;
            let mut q = m;
            let mut centre = true;
            for &c in &coord[..d] {
                let o = q % 3;
                q /= 3;
                centre &= o == 1;
                j += ((c + n + o - 1) % n) * s;
                s *= n;
            }
            // von Neumann: exactly one axis moved.
            let moved = {
                let mut q = m;
                let mut k = 0;
                for _ in 0..d {
                    k += (q % 3 != 1) as usize;
                    q /= 3;
                }
                k
            };
            if !centre && (!self.von_neumann || moved == 1) {
                nb += (self.cur[j] != 0) as usize;
            }
        }
        let c = self.cur[i];
        let ok = if c != 0 { self.survive[nb] } else { self.birth[nb] };
        if ok == 0 {
            0
        } else if c != 0 {
            c.saturating_add(1)
        } else {
            1
        }
    }

    /// Reference stepper built on `naive_next`. Slow; for tests.
    pub fn step_naive(&mut self) {
        let mut alive = 0;
        for i in 0..self.len {
            let v = self.naive_next(i);
            alive += (v != 0) as usize;
            self.nxt[i] = v;
        }
        std::mem::swap(&mut self.cur, &mut self.nxt);
        self.alive = alive;
        self.generation = self.generation.wrapping_add(1);
    }

    /// Fill with a random seed. The shape is taken over the (up to three) shown
    /// axes only; the hidden axes are filled throughout, since in high
    /// dimensions an inscribed ball holds almost none of the cube.
    pub fn randomize(&mut self, density: f32, shape: u32, seed: u64) {
        let (d, n) = (self.d, self.n);
        let shown = d.min(3);
        let mut rng = Rng::new(seed);
        let half = n as f32 * 0.5;
        let radius = half * 0.92;
        let inner = radius * 0.72;
        let mut coord = [0usize; MAX_DIM];
        let mut alive = 0;
        for i in 0..self.len {
            let mut r2 = 0.0f32;
            for c in &coord[..shown] {
                let f = *c as f32 + 0.5 - half;
                r2 += f * f;
            }
            let inside = match shape {
                SHAPE_BALL => r2 <= radius * radius,
                SHAPE_SHELL => r2 <= radius * radius && r2 >= inner * inner,
                _ => true,
            };
            let on = inside && rng.next_f32() < density;
            self.cur[i] = on as u8;
            alive += on as usize;
            // odometer
            for c in coord[..d].iter_mut() {
                *c += 1;
                if *c < n {
                    break;
                }
                *c = 0;
            }
        }
        self.alive = alive;
        self.generation = 0;
    }

    pub fn clear(&mut self) {
        self.cur.fill(0);
        self.alive = 0;
        self.generation = 0;
    }

    pub fn index(&self, coord: &[usize]) -> usize {
        let mut j = 0;
        let mut s = 1;
        for &c in coord.iter().take(self.d) {
            j += (c % self.n) * s;
            s *= self.n;
        }
        j
    }

    /// Paint (`on`) or erase a blob centred on `centre` (d coordinates, wrapped).
    /// Over the shown axes it is a ball of the given radius. Over the hidden
    /// axes it covers either just the centre's coordinates (`all_hidden` false)
    /// or every hidden coordinate (`all_hidden` true). When painting, each cell
    /// in the blob is set with probability `fill`.
    pub fn paint(&mut self, centre: &[usize], radius: u32, on: bool, all_hidden: bool, fill: f32) {
        let (d, n) = (self.d, self.n);
        let shown = d.min(3);
        let r = (radius as i64).min(n as i64 / 2);
        let r2 = r * r + r;
        let hidden = d - shown;
        let hid_count = if all_hidden { n.pow(hidden as u32) } else { 1 };
        let mut strides = [0usize; MAX_DIM];
        let mut s = 1;
        for st in strides[..d].iter_mut() {
            *st = s;
            s *= n;
        }
        // Base index of the hidden part.
        let mut hid_base = 0;
        for a in shown..d {
            hid_base += (centre[a] % n) * strides[a];
        }
        let span = 2 * r + 1;
        let span_y = if shown >= 2 { span } else { 1 };
        let span_z = if shown >= 3 { span } else { 1 };
        let hstride = if hidden > 0 { strides[shown] } else { 0 };
        for dz in 0..span_z {
            for dy in 0..span_y {
                for dx in 0..span {
                    let o = [dx as i64 - r, dy as i64 - r, dz as i64 - r];
                    let o = [o[0], if shown >= 2 { o[1] } else { 0 }, if shown >= 3 { o[2] } else { 0 }];
                    if o[0] * o[0] + o[1] * o[1] + o[2] * o[2] > r2 {
                        continue;
                    }
                    let mut base = 0;
                    for a in 0..shown {
                        base += ((centre[a] as i64 + o[a]).rem_euclid(n as i64) as usize) * strides[a];
                    }
                    for h in 0..hid_count {
                        let i = base + if all_hidden { h * hstride } else { hid_base };
                        let was = self.cur[i] != 0;
                        if on {
                            if !was && (fill >= 1.0 || self.rng.next_f32() < fill) {
                                self.cur[i] = 1;
                                self.alive += 1;
                            }
                        } else if was {
                            self.cur[i] = 0;
                            self.alive -= 1;
                        }
                    }
                }
            }
        }
    }

    /// Turn on `count` random single cells ("foam").
    pub fn sparks(&mut self, count: usize) {
        for _ in 0..count {
            let i = self.rng.below(self.len);
            if self.cur[i] == 0 {
                self.cur[i] = 1;
                self.alive += 1;
            }
        }
    }

    pub fn random_coord(&mut self, out: &mut [usize]) {
        for c in out.iter_mut().take(self.d) {
            *c = self.rng.below(self.n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn side_limits() {
        assert_eq!(max_side(3), 161);
        assert_eq!(max_side(4), 45);
        assert_eq!(max_side(11), 4);
        for d in 1..=MAX_DIM {
            assert!(max_side(d).pow(d as u32) <= MAX_CELLS);
        }
    }

    #[test]
    fn separable_matches_naive_in_every_dimension() {
        for d in 1..=7usize {
            let n = match d {
                1 => 17,
                2 => 9,
                3 => 6,
                4 => 5,
                5 => 4,
                _ => 3,
            };
            let k = moore(d) as u32;
            // A rule that keeps things changing: born / survive on middle fractions.
            let b = [(k * 3 / 13, k * 4 / 13)];
            let s = [(k * 2 / 13, k * 5 / 13)];
            let mut fast = NdSim::new(d, n, 1);
            let mut slow = NdSim::new(d, n, 1);
            fast.randomize(0.35, SHAPE_SOUP, 7 + d as u64);
            slow.randomize(0.35, SHAPE_SOUP, 7 + d as u64);
            fast.set_rule_ranges(&b, &s);
            slow.set_rule_ranges(&b, &s);
            for g in 0..12 {
                fast.step();
                slow.step_naive();
                assert_eq!(fast.cur, slow.cur, "d={d} gen={g}");
                assert_eq!(fast.alive, slow.alive);
                assert_eq!(fast.alive, fast.cur.iter().filter(|&&c| c != 0).count());
            }
        }
    }

    #[test]
    fn von_neumann_matches_naive() {
        for d in 1..=6usize {
            let n = [0, 13, 9, 6, 5, 4, 4][d];
            let k = von_neumann(d) as u32;
            let mut fast = NdSim::new(d, n, 1);
            fast.set_von_neumann(true);
            fast.randomize(0.35, SHAPE_SOUP, 3 + d as u64);
            fast.set_rule_ranges(&[(1, 1), (k / 2 + 1, k / 2 + 1)], &[(1, k / 2)]);
            let mut slow = NdSim::new(d, n, 1);
            slow.set_von_neumann(true);
            slow.cur.copy_from_slice(&fast.cur);
            slow.set_rule_ranges(&[(1, 1), (k / 2 + 1, k / 2 + 1)], &[(1, k / 2)]);
            for g in 0..10 {
                fast.step();
                slow.step_naive();
                assert_eq!(fast.cur, slow.cur, "d={d} gen={g}");
            }
        }
    }

    #[test]
    fn eleven_dimensions_use_wide_sums() {
        let mut s = NdSim::new(11, 3, 2);
        s.randomize(0.5, SHAPE_SOUP, 3);
        let k = moore(11) as u32;
        s.set_rule_ranges(&[(k / 3, k / 2)], &[(k / 4, k / 2)]);
        let before = NdSim { cur: s.cur.clone(), ..NdSim::new(11, 3, 2) };
        let mut before = before;
        before.set_rule_ranges(&[(k / 3, k / 2)], &[(k / 4, k / 2)]);
        s.step();
        // The naive count visits 177146 neighbours per cell: check a sample of cells.
        let mut rng = Rng::new(9);
        for _ in 0..40 {
            let i = rng.below(s.len);
            assert_eq!(s.cur[i], before.naive_next(i), "cell {i}");
        }
    }

    #[test]
    fn classic_life_in_2d() {
        // Blinker: B3/S23 on a 2D torus oscillates with period 2.
        let mut s = NdSim::new(2, 8, 0);
        s.clear();
        s.set_rule_ranges(&[(3, 3)], &[(2, 3)]);
        for x in 2..5 {
            s.cur[x + 8 * 4] = 1;
        }
        s.alive = 3;
        s.step();
        let vert: Vec<usize> = (0..64).filter(|&i| s.cur[i] != 0).collect();
        assert_eq!(vert, vec![3 + 8 * 3, 3 + 8 * 4, 3 + 8 * 5]);
        s.step();
        let horiz: Vec<usize> = (0..64).filter(|&i| s.cur[i] != 0).collect();
        assert_eq!(horiz, vec![2 + 8 * 4, 3 + 8 * 4, 4 + 8 * 4]);
    }

    #[test]
    fn paint_counts() {
        let mut s = NdSim::new(3, 10, 5);
        s.clear();
        s.paint(&[0, 0, 0], 1, true, false, 1.0);
        assert_eq!(s.alive, 19);
        s.paint(&[0, 0, 0], 1, false, false, 1.0);
        assert_eq!(s.alive, 0);
        let mut h = NdSim::new(5, 4, 5);
        h.clear();
        h.paint(&[1, 1, 1, 0, 0], 0, true, true, 1.0);
        assert_eq!(h.alive, 16); // every hidden coordinate of one shown cell
        assert_eq!(h.alive, h.cur.iter().filter(|&&c| c != 0).count());
    }
}
