//! Core 3D cellular automaton: a Life-like rule on a toroidal cube, where a
//! cell's birth/survival depends on how many of its 26 neighbours are alive.
//!
//! Storage
//! -------
//! Cells live in a padded `(n+2)^3` byte array. A byte is `0` when dead, or the
//! cell's age (`1` = born on the last step) when alive, saturating at 255. The
//! one-cell halo is a copy of the opposite face, so the hot loops never wrap
//! indices or branch on bounds. That halo is what makes the grid toroidal.
//!
//! Speed
//! -----
//! A 3x3x3 box sum is three 1-D sums, so the Moore-26 count costs about nine
//! byte adds per cell instead of 26 loads. `step_naive` keeps the textbook
//! version as the reference for tests and benchmarks.
//!
//! Hand-off to the renderer
//! ------------------------
//! `build_instances` writes one packed `u32` per drawn cube:
//!   bits  0..22  linear index  x + n*(y + n*z)
//!   bits 22..29  age, clamped to 127 (drives colour)
//!   bit  29      dying: the cell died on the last step and shrinks away

pub const MAX_SIZE: usize = 160;
pub const LIN_BITS: u32 = 22;
pub const LIN_MASK: u32 = (1 << LIN_BITS) - 1;
pub const AGE_SHIFT: u32 = LIN_BITS;
pub const AGE_CAP: u8 = 127;
pub const DYING_BIT: u32 = 1 << 29;
/// Bit k of a rule mask means "a neighbour count of k triggers the rule".
pub const RULE_MASK: u32 = (1 << 27) - 1;

/// B6/S567, the "5766" rule.
pub const DEFAULT_BIRTH: u32 = 1 << 6;
pub const DEFAULT_SURVIVE: u32 = (1 << 5) | (1 << 6) | (1 << 7);

pub const SHAPE_BALL: u32 = 0;
pub const SHAPE_SOUP: u32 = 1;
pub const SHAPE_SHELL: u32 = 2;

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
}

#[inline(always)]
fn occ(c: u8) -> u8 {
    (c != 0) as u8
}

/// Shared by both steppers so they can only disagree in neighbour counting.
#[inline(always)]
fn next_state(c: u8, neighbours: u32, birth: u32, survive: u32) -> u8 {
    let allowed = if c != 0 { survive } else { birth };
    if ((allowed >> neighbours) & 1) == 0 {
        return 0;
    }
    if c != 0 {
        c.saturating_add(1)
    } else {
        1
    }
}

/// Copies the interior faces into the halo so that the grid wraps around.
fn wrap_halo(a: &mut [u8], n: usize, p: usize) {
    let idx = |x: usize, y: usize, z: usize| x + p * (y + p * z);
    // x faces (covers every padded (y, z))
    for z in 0..p {
        for y in 0..p {
            a[idx(0, y, z)] = a[idx(n, y, z)];
            a[idx(n + 1, y, z)] = a[idx(1, y, z)];
        }
    }
    // y faces (now x includes its halo, so the edges and corners are right)
    for z in 0..p {
        for x in 0..p {
            a[idx(x, 0, z)] = a[idx(x, n, z)];
            a[idx(x, n + 1, z)] = a[idx(x, 1, z)];
        }
    }
    // z faces
    for y in 0..p {
        for x in 0..p {
            a[idx(x, y, 0)] = a[idx(x, y, n)];
            a[idx(x, y, n + 1)] = a[idx(x, y, 1)];
        }
    }
}

pub struct Sim {
    n: usize,
    p: usize,
    cur: Vec<u8>,
    nxt: Vec<u8>,
    sx: Vec<u8>,
    sy: Vec<u8>,
    birth: u32,
    survive: u32,
    alive: usize,
    generation: u32,
    /// Packed cells that died on the last step (see module docs).
    dying: Vec<u32>,
    /// (padded index, linear index) of every live cell. Filled by the stepper, so
    /// rendering costs O(live cells) rather than O(volume). See `live_dirty`.
    live: Vec<(u32, u32)>,
    /// Set by edits (paint, randomize, clear). `live` is rebuilt lazily from that.
    live_dirty: bool,
    /// Packed cubes to draw this frame, rebuilt by `build_instances`.
    instances: Vec<u32>,
    /// Result of the last `pick`: first live cell along the ray, or -1.
    pub pick_hit: i32,
    /// Result of the last `pick`: the empty cell just before it (or the entry voxel), or -1.
    pub pick_place: i32,
}

impl Sim {
    pub fn new(n: usize, seed: u64) -> Self {
        let n = n.clamp(4, MAX_SIZE);
        let p = n + 2;
        let vol = p * p * p;
        let mut sim = Sim {
            n,
            p,
            cur: vec![0; vol],
            nxt: vec![0; vol],
            sx: vec![0; vol],
            sy: vec![0; vol],
            birth: DEFAULT_BIRTH,
            survive: DEFAULT_SURVIVE,
            alive: 0,
            generation: 0,
            dying: Vec::new(),
            live: Vec::with_capacity(n * n * n),
            live_dirty: true,
            instances: Vec::with_capacity(n * n * n),
            pick_hit: -1,
            pick_place: -1,
        };
        sim.randomize(0.3, SHAPE_BALL, seed);
        sim
    }

    pub fn size(&self) -> usize {
        self.n
    }

    pub fn alive(&self) -> usize {
        self.alive
    }

    pub fn generation(&self) -> u32 {
        self.generation
    }

    pub fn instances_ptr(&self) -> *const u32 {
        self.instances.as_ptr()
    }

    /// Age of the cell at logical coordinates (0 = dead). Mostly for tests.
    pub fn cell(&self, x: usize, y: usize, z: usize) -> u8 {
        self.cur[self.pidx(x + 1, y + 1, z + 1)]
    }

    #[inline(always)]
    fn pidx(&self, x: usize, y: usize, z: usize) -> usize {
        x + self.p * (y + self.p * z)
    }

    #[inline(always)]
    fn lin_of(&self, c: [i32; 3]) -> usize {
        c[0] as usize + self.n * (c[1] as usize + self.n * c[2] as usize)
    }

    #[inline(always)]
    fn coords(&self, lin: usize) -> (i32, i32, i32) {
        let n = self.n;
        ((lin % n) as i32, ((lin / n) % n) as i32, (lin / (n * n)) as i32)
    }

    fn sync_halo(&mut self) {
        let (n, p) = (self.n, self.p);
        wrap_halo(&mut self.cur, n, p);
    }

    pub fn set_rule(&mut self, birth: u32, survive: u32) {
        self.birth = birth & RULE_MASK;
        self.survive = survive & RULE_MASK;
    }

    fn commit(&mut self, alive: usize) {
        std::mem::swap(&mut self.cur, &mut self.nxt);
        self.alive = alive;
        self.generation = self.generation.wrapping_add(1);
        self.sync_halo();
        self.live_dirty = false; // the stepper just refilled `live`
    }

    /// Rebuild `live` from the grid. Only needed after edits; steps keep it current.
    fn rebuild_live(&mut self) {
        let (n, p) = (self.n, self.p);
        self.live.clear();
        for z in 1..=n {
            for y in 1..=n {
                let base = p * (y + p * z);
                let lbase = n * ((y - 1) + n * (z - 1));
                for x in 1..=n {
                    if self.cur[base + x] != 0 {
                        self.live.push(((base + x) as u32, (lbase + x - 1) as u32));
                    }
                }
            }
        }
        self.live_dirty = false;
    }

    /// Advance one generation with separable neighbour sums.
    pub fn step(&mut self) {
        let (n, p) = (self.n, self.p);
        let pp = p * p;
        let (birth, survive) = (self.birth, self.survive);

        // Pass 1: sx[i] = occ(x-1) + occ(x) + occ(x+1), for every padded (y, z) row.
        {
            let cur = &self.cur[..];
            let sx = &mut self.sx[..];
            for row in 0..pp {
                let base = row * p;
                for i in base + 1..=base + n {
                    sx[i] = occ(cur[i - 1]) + occ(cur[i]) + occ(cur[i + 1]);
                }
            }
        }

        // Pass 2: sy[i] = sx(y-1) + sx(y) + sx(y+1), for interior y and every padded z.
        {
            let sx = &self.sx[..];
            let sy = &mut self.sy[..];
            for z in 0..p {
                for y in 1..=n {
                    let base = p * (y + p * z);
                    for i in base + 1..=base + n {
                        sy[i] = sx[i - p] + sx[i] + sx[i + p];
                    }
                }
            }
        }

        // Pass 3: fuse the z-sum with the rule. Total box minus centre = neighbours.
        let mut alive = 0usize;
        self.dying.clear();
        self.live.clear();
        {
            let cur = &self.cur[..];
            let sy = &self.sy[..];
            let nxt = &mut self.nxt[..];
            let dying = &mut self.dying;
            let live = &mut self.live;
            for z in 1..=n {
                for y in 1..=n {
                    let base = p * (y + p * z);
                    let lbase = n * ((y - 1) + n * (z - 1));
                    for x in 1..=n {
                        let i = base + x;
                        let c = cur[i];
                        let total = sy[i - pp] as u32 + sy[i] as u32 + sy[i + pp] as u32;
                        let neighbours = total - occ(c) as u32;
                        let next = next_state(c, neighbours, birth, survive);
                        nxt[i] = next;
                        let lin = (lbase + x - 1) as u32;
                        if next != 0 {
                            alive += 1;
                            live.push((i as u32, lin));
                        } else if c != 0 {
                            dying.push(lin | ((c.min(AGE_CAP) as u32) << AGE_SHIFT) | DYING_BIT);
                        }
                    }
                }
            }
        }
        self.commit(alive);
    }

    /// Reference implementation: 26 explicit neighbour loads per cell.
    pub fn step_naive(&mut self) {
        let (n, p) = (self.n, self.p);
        let pp = p * p;
        let (birth, survive) = (self.birth, self.survive);
        let mut alive = 0usize;
        self.dying.clear();
        self.live.clear();
        let cur = &self.cur[..];
        let nxt = &mut self.nxt[..];
        let dying = &mut self.dying;
        let live = &mut self.live;
        for z in 1..=n {
            for y in 1..=n {
                for x in 1..=n {
                    let i = x + p * (y + p * z);
                    let mut neighbours = 0u32;
                    for dz in [-1isize, 0, 1] {
                        for dy in [-1isize, 0, 1] {
                            for dx in [-1isize, 0, 1] {
                                if dx == 0 && dy == 0 && dz == 0 {
                                    continue;
                                }
                                let j = (i as isize + dx + dy * p as isize + dz * pp as isize) as usize;
                                neighbours += occ(cur[j]) as u32;
                            }
                        }
                    }
                    let c = cur[i];
                    let next = next_state(c, neighbours, birth, survive);
                    nxt[i] = next;
                    let lin = (x - 1) + n * ((y - 1) + n * (z - 1));
                    if next != 0 {
                        alive += 1;
                        live.push((i as u32, lin as u32));
                    } else if c != 0 {
                        dying.push(lin as u32 | ((c.min(AGE_CAP) as u32) << AGE_SHIFT) | DYING_BIT);
                    }
                }
            }
        }
        self.commit(alive);
    }

    /// Fill the grid with a random seed shape. `density` is the fill chance inside the shape.
    pub fn randomize(&mut self, density: f32, shape: u32, seed: u64) {
        let n = self.n;
        let mut rng = Rng::new(seed);
        let half = n as f32 * 0.5;
        let radius = half * 0.92;
        let inner = radius * 0.8;
        self.cur.fill(0);
        let mut alive = 0usize;
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let fx = x as f32 + 0.5 - half;
                    let fy = y as f32 + 0.5 - half;
                    let fz = z as f32 + 0.5 - half;
                    let r2 = fx * fx + fy * fy + fz * fz;
                    let inside = match shape {
                        SHAPE_BALL => r2 <= radius * radius,
                        SHAPE_SHELL => r2 <= radius * radius && r2 >= inner * inner,
                        _ => true,
                    };
                    if inside && rng.next_f32() < density {
                        let i = self.pidx(x + 1, y + 1, z + 1);
                        self.cur[i] = 1;
                        alive += 1;
                    }
                }
            }
        }
        self.alive = alive;
        self.generation = 0;
        self.dying.clear();
        self.live_dirty = true;
        self.sync_halo();
    }

    pub fn clear(&mut self) {
        self.cur.fill(0);
        self.alive = 0;
        self.generation = 0;
        self.dying.clear();
        self.live_dirty = true;
    }

    /// Set (`on`) or clear (`!on`) a spherical brush around linear cell `lin`. Wraps at the edges.
    pub fn paint(&mut self, lin: usize, radius: u32, on: bool) {
        if lin >= self.n * self.n * self.n {
            return;
        }
        let n = self.n as i32;
        let (x0, y0, z0) = self.coords(lin);
        let r = radius as i32;
        let r2 = r * r + r; // 0 -> centre only, 1 -> 19 cells, 2 -> ~60
        for dz in -r..=r {
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx * dx + dy * dy + dz * dz > r2 {
                        continue;
                    }
                    let x = (x0 + dx).rem_euclid(n) as usize;
                    let y = (y0 + dy).rem_euclid(n) as usize;
                    let z = (z0 + dz).rem_euclid(n) as usize;
                    let i = self.pidx(x + 1, y + 1, z + 1);
                    let was = self.cur[i] != 0;
                    if on && !was {
                        self.cur[i] = 1;
                        self.alive += 1;
                    } else if !on && was {
                        self.cur[i] = 0;
                        self.alive -= 1;
                    }
                }
            }
        }
        self.live_dirty = true;
        self.sync_halo();
    }

    /// Cast a ray in grid space (the cube is [0, n]^3) and run an Amanatides-Woo
    /// voxel walk. Sets `pick_hit` to the first live cell, and `pick_place` to the
    /// empty voxel just in front of it. With no hit, `pick_place` is the voxel where
    /// the ray enters the cube.
    pub fn pick(&mut self, origin: [f32; 3], dir: [f32; 3]) {
        self.pick_hit = -1;
        self.pick_place = -1;
        let n = self.n as f32;
        let max_i = self.n as i32 - 1;

        // Slab test against the box.
        let (mut t_near, mut t_far) = (0.0f32, f32::INFINITY);
        for a in 0..3 {
            if dir[a].abs() < 1e-12 {
                if origin[a] < 0.0 || origin[a] > n {
                    return;
                }
            } else {
                let inv = 1.0 / dir[a];
                let (mut t0, mut t1) = ((0.0 - origin[a]) * inv, (n - origin[a]) * inv);
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }
                t_near = t_near.max(t0);
                t_far = t_far.min(t1);
                if t_near > t_far {
                    return;
                }
            }
        }

        let mut cell = [0i32; 3];
        let mut step = [0i32; 3];
        let mut t_max = [f32::INFINITY; 3];
        let mut t_delta = [f32::INFINITY; 3];
        for a in 0..3 {
            let e = origin[a] + dir[a] * t_near;
            cell[a] = (e.floor() as i32).clamp(0, max_i);
            if dir[a] > 0.0 {
                step[a] = 1;
                t_delta[a] = 1.0 / dir[a];
                t_max[a] = (cell[a] as f32 + 1.0 - origin[a]) / dir[a];
            } else if dir[a] < 0.0 {
                step[a] = -1;
                t_delta[a] = -1.0 / dir[a];
                t_max[a] = (cell[a] as f32 - origin[a]) / dir[a];
            }
        }

        let entry = cell;
        let mut prev: Option<[i32; 3]> = None;
        loop {
            let (x, y, z) = (cell[0] as usize, cell[1] as usize, cell[2] as usize);
            if self.cur[self.pidx(x + 1, y + 1, z + 1)] != 0 {
                self.pick_hit = self.lin_of(cell) as i32;
                self.pick_place = prev.map_or(-1, |c| self.lin_of(c) as i32);
                return;
            }
            prev = Some(cell);
            let a = if t_max[0] < t_max[1] {
                if t_max[0] < t_max[2] { 0 } else { 2 }
            } else if t_max[1] < t_max[2] {
                1
            } else {
                2
            };
            if t_max[a] > t_far {
                break;
            }
            cell[a] += step[a];
            if cell[a] < 0 || cell[a] > max_i {
                break;
            }
            t_max[a] += t_delta[a];
        }
        self.pick_place = self.lin_of(entry) as i32;
    }

    /// Collect the cubes to draw: every live cell with at least one exposed face,
    /// plus cells that died on the last step while `t < 1` (they shrink away).
    /// Returns the number of entries; read them through `instances_ptr`.
    pub fn build_instances(&mut self, t: f32) -> usize {
        if self.live_dirty {
            self.rebuild_live();
        }
        let (p, pp) = (self.p, self.p * self.p);
        let cur = &self.cur[..];
        let out = &mut self.instances;
        out.clear();
        for &(i, lin) in &self.live {
            let i = i as usize;
            let exposed = cur[i - 1] == 0
                || cur[i + 1] == 0
                || cur[i - p] == 0
                || cur[i + p] == 0
                || cur[i - pp] == 0
                || cur[i + pp] == 0;
            if exposed {
                out.push(lin | ((cur[i].min(AGE_CAP) as u32) << AGE_SHIFT));
            }
        }
        if t < 1.0 {
            out.extend_from_slice(&self.dying);
        }
        out.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Live cells in the interior only (the halo mirrors it, so counting it double-counts).
    fn interior_live(s: &Sim) -> usize {
        let mut n = 0;
        for z in 0..s.n {
            for y in 0..s.n {
                for x in 0..s.n {
                    n += (s.cell(x, y, z) != 0) as usize;
                }
            }
        }
        n
    }

    /// Reference render list: scan the whole volume (what `build_instances` used to do).
    fn scan_instances(s: &Sim, t: f32) -> Vec<u32> {
        let (n, p) = (s.n, s.p);
        let pp = p * p;
        let mut out = Vec::new();
        for z in 1..=n {
            for y in 1..=n {
                for x in 1..=n {
                    let i = x + p * (y + p * z);
                    let c = s.cur[i];
                    if c == 0 {
                        continue;
                    }
                    let exposed = s.cur[i - 1] == 0
                        || s.cur[i + 1] == 0
                        || s.cur[i - p] == 0
                        || s.cur[i + p] == 0
                        || s.cur[i - pp] == 0
                        || s.cur[i + pp] == 0;
                    if exposed {
                        let lin = (x - 1) + n * ((y - 1) + n * (z - 1));
                        out.push(lin as u32 | ((c.min(AGE_CAP) as u32) << AGE_SHIFT));
                    }
                }
            }
        }
        if t < 1.0 {
            out.extend_from_slice(&s.dying);
        }
        out
    }

    #[test]
    fn render_list_follows_edits() {
        let mut s = Sim::new(10, 3);
        s.build_instances(1.0); // primes the live list
        s.paint(s.lin_of([4, 4, 4]), 2, true);
        assert_eq!(s.build_instances(1.0), scan_instances(&s, 1.0).len());
        assert_eq!(s.instances, scan_instances(&s, 1.0));
        s.paint(s.lin_of([4, 4, 4]), 1, false);
        s.step();
        s.build_instances(0.25);
        assert_eq!(s.instances, scan_instances(&s, 0.25));
        s.clear();
        assert_eq!(s.build_instances(0.0), 0);
    }

    const RULES: [(u32, u32); 2] = [
        (DEFAULT_BIRTH, DEFAULT_SURVIVE),
        (1 << 5, (1 << 4) | (1 << 5)), // B5/S45
    ];

    #[test]
    fn separable_matches_naive_over_many_generations() {
        for &(birth, survive) in &RULES {
            for &(n, seed) in &[(6usize, 1u64), (9, 2), (12, 3)] {
                let mut fast = Sim::new(n, seed);
                let mut slow = Sim::new(n, seed);
                fast.set_rule(birth, survive);
                slow.set_rule(birth, survive);
                for gen in 0..30 {
                    fast.step();
                    slow.step_naive();
                    assert_eq!(fast.cur, slow.cur, "grid differs: n={n} gen={gen}");
                    assert_eq!(fast.alive, slow.alive, "alive differs: n={n} gen={gen}");
                    assert_eq!(fast.dying, slow.dying, "dying differs: n={n} gen={gen}");
                    assert_eq!(fast.alive, interior_live(&fast));
                    // The render list must agree too, and match a full scan of the grid.
                    let a = fast.build_instances(0.5);
                    let b = slow.build_instances(0.5);
                    assert_eq!(a, b);
                    assert_eq!(fast.instances, slow.instances, "render list differs: n={n} gen={gen}");
                    assert_eq!(fast.instances, scan_instances(&fast, 0.5), "stale live list: n={n} gen={gen}");
                }
            }
        }
    }

    #[test]
    fn halo_matches_wrapped_interior() {
        let mut s = Sim::new(8, 9);
        s.step();
        let n = s.n;
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    assert_eq!(s.cell(x, y, z), s.cur[s.pidx(x + 1, y + 1, z + 1)]);
                }
            }
        }
        // Left halo of row (y=0,z=0) must be the right interior face.
        assert_eq!(s.cur[s.pidx(0, 1, 1)], s.cell(n - 1, 0, 0));
        assert_eq!(s.cur[s.pidx(n + 1, 1, 1)], s.cell(0, 0, 0));
    }

    #[test]
    fn pick_finds_first_live_cell_and_the_empty_cell_before_it() {
        let mut s = Sim::new(12, 0);
        s.clear();
        let i = s.pidx(6, 6, 6); // logical (5,5,5)
        s.cur[i] = 1;
        s.alive = 1;
        s.sync_halo();
        s.pick([-2.0, 5.5, 5.5], [1.0, 0.0, 0.0]);
        assert_eq!(s.pick_hit, s.lin_of([5, 5, 5]) as i32);
        assert_eq!(s.pick_place, s.lin_of([4, 5, 5]) as i32);
    }

    #[test]
    fn pick_miss_aims_at_entry_voxel() {
        let mut s = Sim::new(12, 0);
        s.clear();
        s.pick([-2.0, 0.5, 0.5], [1.0, 0.0, 0.0]);
        assert_eq!(s.pick_hit, -1);
        assert_eq!(s.pick_place, s.lin_of([0, 0, 0]) as i32);
        s.pick([-2.0, 50.0, 0.5], [1.0, 0.0, 0.0]); // misses the box entirely
        assert_eq!(s.pick_place, -1);
    }

    #[test]
    fn paint_updates_alive_count() {
        let mut s = Sim::new(10, 5);
        s.clear();
        s.paint(0, 1, true);
        assert_eq!(s.alive, 19);
        assert_eq!(s.alive, interior_live(&s));
        s.paint(0, 1, false);
        assert_eq!(s.alive, 0);
    }
}
