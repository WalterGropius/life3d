//! Turns an N-dimensional state into something the 3D renderer can draw, and
//! computes the flow field (where life is moving) the way the 2D Life Flow does.
//!
//! Views
//! -----
//! * `DIRECT`  (3D)  the grid itself.
//! * `HISTORY` (1D, 2D) the current line / plane on top, older generations
//!   stacked underneath, so time is the vertical axis.
//! * `SLICE`   (4D+) the 3D section at fixed hidden coordinates.
//! * `SHADOW`  (4D+) every hidden coordinate summed into each shown voxel; the
//!   level is the live fraction and the hue is where along axis 4 the life sits.
//! * `UNFOLD`  (4D+) the whole torus at once: hidden axis k goes along shown
//!   axis k mod 3, one level up, so the grid becomes blocks of blocks.
//!
//! Flow
//! ----
//! Births minus deaths around each voxel, weighted by direction (the first
//! moment of the change field over the 26-neighbourhood). Using the change over
//! two generations cancels period-2 blinkers, so only things that travel keep a
//! vector. An exponential average plus two diffusion passes smooth it into a
//! field. All of it is separable, like the neighbour count. Big volumes get
//! the flow at a coarser resolution (FLOW_BUDGET samples at most): it is
//! smooth anyway, and that keeps the update a few ms. Unfolded volumes whose
//! blocks are too small to coarsen use the shadow's flow in every block.
//!
//! Hand-off
//! --------
//! `inst` holds two u32 per cube: the packed cell (bits 0..22 display index,
//! 22..29 level, bit 29 dying), and the flow word (three i8 flow components
//! scaled by 100, then one byte of hue for the 4th axis).

use crate::nd::{NdSim, MAX_DIM};

pub const VIEW_DIRECT: u32 = 0;
pub const VIEW_HISTORY: u32 = 1;
pub const VIEW_SLICE: u32 = 2;
pub const VIEW_SHADOW: u32 = 3;
pub const VIEW_UNFOLD: u32 = 4;

pub const LIN_BITS: u32 = 22;
pub const LEVEL_SHIFT: u32 = 22;
pub const LEVEL_CAP: u8 = 127;
pub const DYING_BIT: u32 = 1 << 29;

const FLOW_EMA: f32 = 0.3;
const FLOW_GAIN: f32 = 4.0;
const HAZE_MIN: f32 = 0.05;
const HAZE_CAP: usize = 400_000;
const FLOW_BUDGET: usize = 160_000;

/// Hundredths, rounded, as an i8 in a byte. By hand: f32::round is a slow call in wasm.
#[inline]
pub fn q8(v: f32) -> u32 {
    let h = (v * 100.0).clamp(-127.0, 127.0);
    ((h + 0.5f32.copysign(h)) as i32 as u8) as u32
}

#[inline]
fn word(vx: f32, vy: f32, vz: f32, extra: u8) -> u32 {
    q8(vx) | (q8(vy) << 8) | (q8(vz) << 16) | ((extra as u32) << 24)
}

/// One cyclic 1-D operation along axis `a` of a box with block period `per`:
/// a 3-sum (`diff` false) or the central difference next - previous (`diff` true).
/// An axis of period 1 has no neighbours: the sum copies, the difference is zero.
fn line_op(src: &[f32], dst: &mut [f32], dims: [usize; 3], a: usize, per: usize, diff: bool) {
    if per < 3 {
        if diff {
            dst.fill(0.0);
        } else {
            dst.copy_from_slice(src);
        }
        return;
    }
    let st = match a {
        0 => 1,
        1 => dims[0],
        _ => dims[0] * dims[1],
    };
    let l = dims[a];
    let block = l * st;
    if st == 1 {
        for (row, out) in src.chunks_exact(l).zip(dst.chunks_exact_mut(l)) {
            for (rb, ob) in row.chunks(per).zip(out.chunks_mut(per)) {
                let p = rb.len();
                if p < 3 {
                    ob.copy_from_slice(rb);
                    if diff {
                        ob.fill(0.0);
                    }
                    continue;
                }
                if diff {
                    ob[0] = rb[1] - rb[p - 1];
                    for k in 1..p - 1 {
                        ob[k] = rb[k + 1] - rb[k - 1];
                    }
                    ob[p - 1] = rb[0] - rb[p - 2];
                } else {
                    ob[0] = rb[p - 1] + rb[0] + rb[1];
                    for k in 1..p - 1 {
                        ob[k] = rb[k - 1] + rb[k] + rb[k + 1];
                    }
                    ob[p - 1] = rb[p - 2] + rb[p - 1] + rb[0];
                }
            }
        }
        return;
    }
    for (sb, db) in src.chunks_exact(block).zip(dst.chunks_exact_mut(block)) {
        for x in 0..l {
            let local = x % per;
            let b = x - local;
            let xm = b + (local + per - 1) % per;
            let xp = b + (local + 1) % per;
            let m = &sb[xm * st..xm * st + st];
            let c = &sb[x * st..x * st + st];
            let p = &sb[xp * st..xp * st + st];
            let o = &mut db[x * st..x * st + st];
            if diff {
                for ((o, &m), &p) in o.iter_mut().zip(m).zip(p) {
                    *o = p - m;
                }
            } else {
                for (((o, &m), &c), &p) in o.iter_mut().zip(m).zip(c).zip(p) {
                    *o = m + c + p;
                }
            }
        }
    }
}

/// v = 0.4 v + 0.6 * mean of the 2 * (active axes) face neighbours, using the
/// 3-sums: the neighbours along axis a are (3-sum along a) - v.
fn diffuse(v: &mut Vec<f32>, t: &mut Vec<f32>, acc: &mut Vec<f32>, dims: [usize; 3], per: [usize; 3]) {
    let active: Vec<usize> = (0..3).filter(|&a| per[a] >= 3).collect();
    if active.is_empty() {
        return;
    }
    let w = 0.6 / (2 * active.len()) as f32;
    let keep = 0.4 - w * active.len() as f32;
    for (o, &x) in acc.iter_mut().zip(v.iter()) {
        *o = x * keep;
    }
    for &a in &active {
        line_op(v, t, dims, a, per[a], false);
        for (o, &x) in acc.iter_mut().zip(t.iter()) {
            *o += x * w;
        }
    }
    std::mem::swap(v, acc);
}

/// Append the cubes of one row that are `on` (0 or 1 each) to `out`, eight
/// flags at a time: testing them one by one costs a wrong guess every few cells.
#[inline]
fn collect(on: &[u8], level: &[u8], bits: u32, flow: &impl Fn(usize) -> u32, i0: usize, out: &mut Vec<u32>) {
    for (k, part) in on.chunks(8).enumerate() {
        let mut flags = [0u8; 8];
        flags[..part.len()].copy_from_slice(part);
        let mut flags = u64::from_le_bytes(flags);
        while flags != 0 {
            let x = 8 * k + flags.trailing_zeros() as usize / 8;
            out.extend_from_slice(&[(i0 + x) as u32 | ((level[x] as u32) << LEVEL_SHIFT) | bits, flow(x)]);
            flags &= flags - 1;
        }
    }
}

pub struct Display {
    pub view: u32,
    d: usize,
    n: usize,
    /// Display volume size and the block period used for exposure tests.
    pub dims: [usize; 3],
    per: [usize; 3],
    vol: Vec<u8>,
    prev: Vec<u8>,
    /// HISTORY: flow word per display voxel (older layers keep their colour).
    hist_word: Vec<u32>,
    /// SLICE / SHADOW / UNFOLD: hue byte per display voxel.
    extra: Vec<u8>,
    /// Flow domain: the display volume (or its top layer in HISTORY), coarsened
    /// by `fscale`, or the shadow's n³ when `fproj`. fmap[a][c] is the flow
    /// coordinate of display coordinate c along axis a.
    fdims: [usize; 3],
    fper: [usize; 3],
    fscale: usize,
    fproj: bool,
    fmap: [Vec<u32>; 3],
    finv: Vec<f32>,
    /// SHADOW: per-voxel accumulators.
    acc: [Vec<f32>; 3],
    rho: [Vec<f32>; 3],
    ri: usize,
    pub vel: [Vec<f32>; 3],
    tmp: [Vec<f32>; 3],
    /// Hidden coordinates of the SLICE view (entries 3..d are used).
    pub slice: [usize; MAX_DIM],
    pub inst: Vec<u32>,
    pub n_live: usize,
    pub n_dying: usize,
    pub haze: Vec<u32>,
    /// Draw list out of date: rebuild it with (true) or without the dying cubes.
    stale: Option<bool>,
    /// Flow word per flow sample, and the dying cubes: scratch for `build`.
    fwords: Vec<u32>,
    dying: Vec<u32>,
    pub pick_hit: i32,
    pub pick_place: i32,
}

impl Display {
    /// `depth` is the number of generations shown in HISTORY (1 = flat).
    pub fn new(sim: &NdSim, view: u32, depth: usize) -> Self {
        let (d, n) = (sim.dim(), sim.side());
        let view = match d {
            1 | 2 => VIEW_HISTORY,
            3 => VIEW_DIRECT,
            _ if matches!(view, VIEW_SLICE | VIEW_SHADOW | VIEW_UNFOLD) => view,
            _ => VIEW_SHADOW,
        };
        let (dims, per) = match view {
            VIEW_HISTORY => {
                let depth = depth.clamp(1, 256);
                let z = if d == 2 { n } else { 1 };
                ([n, depth, z], [n, depth, z])
            }
            VIEW_UNFOLD => {
                let mut c = [0u32; 3];
                for k in 0..d {
                    c[k % 3] += 1;
                }
                ([n.pow(c[0]), n.pow(c[1]), n.pow(c[2])], [n; 3])
            }
            _ => ([n; 3], [n; 3]),
        };
        // Flow resolution: the finest that fits the budget (and, unfolded, divides the blocks).
        let base = if view == VIEW_HISTORY { [dims[0], 1, dims[2]] } else { dims };
        let coarse = |f: usize| base.map(|v| v.div_ceil(f));
        let mut fscale = 0;
        for f in 1..=8 {
            if view == VIEW_UNFOLD && (n % f != 0 || n / f < 3) {
                continue;
            }
            if coarse(f).iter().product::<usize>() <= FLOW_BUDGET {
                fscale = f;
                break;
            }
        }
        let fproj = fscale == 0 && view == VIEW_UNFOLD;
        if fscale == 0 {
            fscale = if fproj { 1 } else { 8 };
        }
        let fdims = if fproj { [n; 3] } else { coarse(fscale) };
        let fper = if fproj {
            [n; 3]
        } else if view == VIEW_UNFOLD {
            [n / fscale; 3]
        } else {
            fdims
        };
        let fmap: [Vec<u32>; 3] = std::array::from_fn(|a| {
            (0..dims[a])
                .map(|c| {
                    if view == VIEW_HISTORY && a == 1 {
                        0
                    } else if fproj {
                        (c % n) as u32
                    } else {
                        (c / fscale) as u32
                    }
                })
                .collect()
        });
        let flen = fdims[0] * fdims[1] * fdims[2];
        let mut count = vec![0.0f32; flen];
        let ys = if view == VIEW_HISTORY { dims[1] - 1..dims[1] } else { 0..dims[1] };
        for z in 0..dims[2] {
            for y in ys.clone() {
                for x in 0..dims[0] {
                    count[fmap[0][x] as usize + fdims[0] * (fmap[1][y] as usize + fdims[1] * fmap[2][z] as usize)] += 1.0;
                }
            }
        }
        let finv = count.iter().map(|&c| if c > 0.0 { 1.0 / c } else { 0.0 }).collect();
        let vlen = dims[0] * dims[1] * dims[2];
        let alen = if view == VIEW_SHADOW { vlen } else { 0 };
        let mut disp = Display {
            view,
            d,
            n,
            dims,
            per,
            vol: vec![0; vlen],
            prev: vec![0; vlen],
            hist_word: if view == VIEW_HISTORY { vec![0; vlen] } else { Vec::new() },
            extra: if view == VIEW_HISTORY { Vec::new() } else { vec![0; vlen] },
            fdims,
            fper,
            fscale,
            fproj,
            fmap,
            finv,
            acc: [vec![0.0; alen], vec![0.0; alen], vec![0.0; alen]],
            rho: [vec![0.0; flen], vec![0.0; flen], vec![0.0; flen]],
            ri: 0,
            vel: [vec![0.0; flen], vec![0.0; flen], vec![0.0; flen]],
            tmp: [vec![0.0; flen], vec![0.0; flen], vec![0.0; flen]],
            slice: [0; MAX_DIM],
            inst: Vec::new(),
            n_live: 0,
            n_dying: 0,
            haze: Vec::new(),
            stale: None,
            fwords: vec![0; flen],
            dying: Vec::new(),
            pick_hit: -1,
            pick_place: -1,
        };
        for a in 3..d {
            disp.slice[a] = n / 2;
        }
        disp.reset(sim);
        disp
    }

    pub fn flow_len(&self) -> usize {
        self.fdims[0] * self.fdims[1] * self.fdims[2]
    }
    pub fn flow_dims(&self) -> [usize; 3] {
        self.fdims
    }
    /// Display voxels per flow sample along an axis, or 0 when the flow is the shadow's.
    pub fn flow_scale(&self) -> usize {
        if self.fproj {
            0
        } else {
            self.fscale
        }
    }
    #[inline]
    fn fidx(&self, x: usize, y: usize, z: usize) -> usize {
        let f = &self.fmap;
        f[0][x] as usize + self.fdims[0] * (f[1][y] as usize + self.fdims[1] * f[2][z] as usize)
    }
    pub fn vol(&self) -> &[u8] {
        &self.vol
    }

    /// Forget the flow and the history (after a reseed, clear or size change).
    pub fn reset(&mut self, sim: &NdSim) {
        for v in &mut self.vel {
            v.fill(0.0);
        }
        self.vol.fill(0);
        self.prev.fill(0);
        self.hist_word.fill(0);
        self.fill_vol(sim, false);
        self.fill_rho();
        self.level_rho();
        self.prev.copy_from_slice(&self.vol);
        self.stale = Some(false);
        self.refresh();
    }

    /// Make the two older densities equal to the current one: nothing has moved.
    fn level_rho(&mut self) {
        let cur = self.rho[self.ri].clone();
        for r in &mut self.rho {
            r.copy_from_slice(&cur);
        }
    }

    /// Call after every step (`advance` true) or edit (`advance` false).
    pub fn update(&mut self, sim: &NdSim, advance: bool) {
        self.absorb(sim, advance);
        self.refresh();
    }

    /// `update` without the draw list, which waits for `refresh`: several steps
    /// or edits in one frame only need the last one's.
    pub fn absorb(&mut self, sim: &NdSim, advance: bool) {
        if self.view != VIEW_HISTORY {
            std::mem::swap(&mut self.prev, &mut self.vol);
        }
        if advance {
            self.ri = (self.ri + 1) % 3;
        }
        self.fill_vol(sim, advance);
        self.fill_rho();
        if advance {
            self.flow();
        }
        if self.view == VIEW_HISTORY {
            self.write_history_top();
        }
        self.stale = Some(advance);
    }

    /// Bring `inst` and `haze` up to date.
    pub fn refresh(&mut self) {
        if let Some(with_dying) = self.stale.take() {
            self.build(with_dying);
        }
    }

    /// Move the SLICE view along hidden axis `a`. The density history restarts
    /// from the new section: the difference between two sections is not motion.
    pub fn set_slice(&mut self, sim: &NdSim, a: usize, value: usize) {
        self.slice[a] = value;
        self.absorb(sim, false);
        self.level_rho();
    }

    /// Fill `vol` (and `extra`) from the sim. In HISTORY, shift the stack down first on a step.
    fn fill_vol(&mut self, sim: &NdSim, advance: bool) {
        let (d, n) = (self.d, self.n);
        let cur = &sim.cur;
        match self.view {
            VIEW_HISTORY => {
                let [x, depth, z] = self.dims;
                if advance && depth > 1 {
                    for zz in 0..z {
                        let base = zz * x * depth;
                        self.vol.copy_within(base + x..base + x * depth, base);
                        self.hist_word.copy_within(base + x..base + x * depth, base);
                    }
                }
                for zz in 0..z {
                    for xx in 0..x {
                        self.vol[xx + x * ((depth - 1) + depth * zz)] = cur[xx + x * zz].min(LEVEL_CAP);
                    }
                }
            }
            VIEW_DIRECT => {
                for (v, &c) in self.vol.iter_mut().zip(cur) {
                    *v = c.min(LEVEL_CAP);
                }
            }
            VIEW_SLICE => {
                let n3 = n * n * n;
                let mut h = 0;
                let mut s = 1;
                for a in 3..d {
                    h += (self.slice[a] % n) * s;
                    s *= n;
                }
                let hue = ((self.slice[3] % n) * 256 / n) as u8;
                let src = &cur[h * n3..h * n3 + n3];
                for ((v, e), &c) in self.vol.iter_mut().zip(self.extra.iter_mut()).zip(src) {
                    *v = c.min(LEVEL_CAP);
                    *e = hue;
                }
            }
            VIEW_SHADOW => {
                let n3 = n * n * n;
                let hcount = sim.len() / n3;
                let [cnt, cs, sn] = &mut self.acc;
                cnt.fill(0.0);
                cs.fill(0.0);
                sn.fill(0.0);
                let trig: Vec<(f32, f32)> = (0..n)
                    .map(|k| {
                        let a = k as f32 / n as f32 * std::f32::consts::TAU;
                        (a.cos(), a.sin())
                    })
                    .collect();
                for h in 0..hcount {
                    let (c, s) = trig[h % n];
                    let block = &cur[h * n3..h * n3 + n3];
                    for (v, &cell) in block.iter().enumerate() {
                        if cell != 0 {
                            cnt[v] += 1.0;
                            cs[v] += c;
                            sn[v] += s;
                        }
                    }
                }
                let inv = 1.0 / hcount as f32;
                for v in 0..n3 {
                    let f = cnt[v] * inv;
                    self.vol[v] = if cnt[v] > 0.0 { ((f * LEVEL_CAP as f32).ceil() as u8).clamp(1, LEVEL_CAP) } else { 0 };
                    let a = sn[v].atan2(cs[v]) / std::f32::consts::TAU;
                    self.extra[v] = (a.rem_euclid(1.0) * 256.0) as u8;
                }
            }
            _ => {
                // UNFOLD: display index is linear in the coordinates, walk it with an odometer.
                let mut w = [0usize; MAX_DIM];
                let stride = [1, self.dims[0], self.dims[0] * self.dims[1]];
                let mut level = [1usize; 3];
                for k in 0..d {
                    w[k] = level[k % 3] * stride[k % 3];
                    level[k % 3] *= n;
                }
                let mut coord = [0usize; MAX_DIM];
                let mut lin = 0usize;
                let hues: Vec<u8> = (0..n).map(|k| (k * 256 / n) as u8).collect();
                for &c in cur.iter() {
                    self.vol[lin] = c.min(LEVEL_CAP);
                    self.extra[lin] = if d > 3 { hues[coord[3]] } else { 0 };
                    for k in 0..d {
                        coord[k] += 1;
                        lin += w[k];
                        if coord[k] < n {
                            break;
                        }
                        coord[k] = 0;
                        lin -= w[k] * n;
                    }
                }
            }
        }
    }

    /// rho[ri] = the shown density (live fraction in SHADOW, else 0 or 1),
    /// averaged into the flow domain.
    fn fill_rho(&mut self) {
        let [dx, dy, dz] = self.dims;
        let shadow = self.view == VIEW_SHADOW;
        let ys = if self.view == VIEW_HISTORY { dy - 1..dy } else { 0..dy };
        let mut rho = std::mem::take(&mut self.rho[self.ri]);
        rho.fill(0.0);
        // Along a row, `run` display voxels at a time share a flow sample (or, projected, a row repeats).
        let (fx, run) = (self.fdims[0], self.fscale);
        for z in 0..dz {
            for y in ys.clone() {
                let row = &self.vol[dx * (y + dy * z)..][..dx];
                let f0 = self.fidx(0, y, z);
                let out = &mut rho[f0..f0 + fx];
                if shadow {
                    for (o, &v) in out.iter_mut().zip(row) {
                        *o += v as f32 / LEVEL_CAP as f32;
                    }
                } else if run == 1 {
                    for part in row.chunks_exact(fx) {
                        for (o, &v) in out.iter_mut().zip(part) {
                            *o += (v != 0) as u8 as f32;
                        }
                    }
                } else {
                    for (o, part) in out.iter_mut().zip(row.chunks(run)) {
                        *o += part.iter().map(|&v| (v != 0) as u32).sum::<u32>() as f32;
                    }
                }
            }
        }
        for (r, &w) in rho.iter_mut().zip(&self.finv) {
            *r *= w;
        }
        self.rho[self.ri] = rho;
    }

    /// Advance the flow field from the change between rho[ri] and the field two steps ago.
    fn flow(&mut self) {
        let dims = self.fdims;
        let per = self.fper;
        let active = (0..3).filter(|&a| per[a] >= 3).count();
        if active == 0 {
            return;
        }
        let deg = 3usize.pow(active as u32) - 1;
        let g = FLOW_GAIN * FLOW_EMA / deg as f32;
        let r_now = self.ri;
        let r_old = (self.ri + 1) % 3; // the slot that is two steps old
        let [t0, t1, t2] = &mut self.tmp;
        for ((o, &a), &b) in t0.iter_mut().zip(&self.rho[r_now]).zip(&self.rho[r_old]) {
            *o = a - b;
        }
        // m_a = (box over the other axes) of (difference along a).
        line_op(t0, t1, dims, 0, per[0], false); // t1 = B0 δ
        line_op(t0, t2, dims, 0, per[0], true); //  t2 = D0 δ
        line_op(t2, t0, dims, 1, per[1], false); // t0 = B1 D0 δ
        line_op(t0, t2, dims, 2, per[2], false); // t2 = m0
        let fold = |v: &mut [f32], m: &[f32]| {
            for (v, &m) in v.iter_mut().zip(m) {
                *v = *v * (1.0 - FLOW_EMA) + m * g;
            }
        };
        fold(&mut self.vel[0], t2);
        line_op(t1, t0, dims, 1, per[1], true); //  t0 = D1 B0 δ
        line_op(t0, t2, dims, 2, per[2], false); // t2 = m1
        fold(&mut self.vel[1], t2);
        line_op(t1, t0, dims, 1, per[1], false); // t0 = B1 B0 δ
        line_op(t0, t2, dims, 2, per[2], true); //  t2 = m2
        fold(&mut self.vel[2], t2);
        for v in &mut self.vel {
            for _ in 0..2 {
                diffuse(v, t0, t1, dims, per);
            }
        }
    }

    fn write_history_top(&mut self) {
        let [x, depth, z] = self.dims;
        for zz in 0..z {
            for xx in 0..x {
                let f = self.fidx(xx, depth - 1, zz);
                self.hist_word[xx + x * ((depth - 1) + depth * zz)] = word(self.vel[0][f], 0.0, self.vel[2][f], 0);
            }
        }
    }

    /// Rebuild the draw list (exposed cubes, then cubes that just died) and the haze list.
    fn build(&mut self, with_dying: bool) {
        let [dx, dy, dz] = self.dims;
        let [px, py, pz] = self.per;
        let (sy, sz) = (dx, dx * dy);
        let history = self.view == VIEW_HISTORY;
        let with_dying = with_dying && !history;
        let mut inst = std::mem::take(&mut self.inst);
        let mut fwords = std::mem::take(&mut self.fwords);
        let mut on = vec![0u8; dx];
        inst.clear();
        let mut dying = std::mem::take(&mut self.dying);
        dying.clear();
        let [vx, vy, vz] = &self.vel;
        for (((o, &x), &y), &z) in fwords.iter_mut().zip(vx).zip(vy).zip(vz) {
            *o = word(x, y, z, 0);
        }
        for z in 0..dz {
            let lz = z % pz;
            let ez = lz == 0 || lz == pz - 1;
            for y in 0..dy {
                let ly = y % py;
                let edge = ez || ly == 0 || ly == py - 1;
                let i0 = dx * (y + dy * z);
                let cur = &self.vol[i0..i0 + dx];
                // Everything at the edge of a block is exposed, so what lies beyond it does not matter.
                let near = |di: isize| if edge { cur } else { &self.vol[i0.wrapping_add_signed(di)..][..dx] };
                let (up, down) = (near(sy as isize), near(-(sy as isize)));
                let (front, back) = (near(sz as isize), near(-(sz as isize)));
                let f0 = self.fidx(0, y, z);
                let fmap = &self.fmap[0][..dx];
                let flow = |x: usize| {
                    if history {
                        self.hist_word[i0 + x]
                    } else {
                        fwords[f0 + fmap[x] as usize] | ((self.extra[i0 + x] as u32) << 24)
                    }
                };
                for (((((o, &v), &a), &b), &c), &d) in on.iter_mut().zip(cur).zip(up).zip(down).zip(front).zip(back) {
                    *o = ((v != 0) & (edge | (a == 0) | (b == 0) | (c == 0) | (d == 0))) as u8;
                }
                for ((o, &v), nb) in on[1..].iter_mut().zip(&cur[1..]).zip(cur.windows(3).map(|w| (w[0] == 0) | (w[2] == 0))) {
                    *o |= ((v != 0) & nb) as u8;
                }
                for block in (0..dx).step_by(px) {
                    for x in [block, block + px - 1] {
                        on[x] = (cur[x] != 0) as u8;
                    }
                }
                collect(&on, cur, 0, &flow, i0, &mut inst);
                if with_dying {
                    let prev = &self.prev[i0..i0 + dx];
                    for ((o, &v), &p) in on.iter_mut().zip(cur).zip(prev) {
                        *o = ((v == 0) & (p != 0)) as u8;
                    }
                    collect(&on, prev, DYING_BIT, &flow, i0, &mut dying);
                }
            }
        }
        self.n_live = inst.len() / 2;
        self.n_dying = dying.len() / 2;
        inst.extend_from_slice(&dying);
        self.inst = inst;
        self.dying = dying;
        self.fwords = fwords;
        self.build_haze();
    }

    /// Haze sprites: one per flow sample that moves, placed at the middle of
    /// the display voxels it covers (`flow_scale` tells the page how big).
    fn build_haze(&mut self) {
        self.haze.clear();
        if self.fproj {
            return;
        }
        let flen = self.flow_len();
        let [fx, fy, _] = self.fdims;
        let [dx, dy, dz] = self.dims;
        let f = self.fscale;
        let [vx, vy, vz] = &self.vel;
        let min2 = HAZE_MIN * HAZE_MIN;
        let moving = |i: usize| vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i] > min2;
        let count = (0..flen).filter(|&i| moving(i)).count();
        let skip = count.div_ceil(HAZE_CAP).max(1);
        let mut k = 0;
        for i in 0..flen {
            if !moving(i) {
                continue;
            }
            k += 1;
            if k % skip != 0 {
                continue;
            }
            let (x, y, z) = (i % fx, (i / fx) % fy, i / (fx * fy));
            let cx = (x * f + f / 2).min(dx - 1);
            let cz = (z * f + f / 2).min(dz - 1);
            let cy = if self.view == VIEW_HISTORY { dy - 1 } else { (y * f + f / 2).min(dy - 1) };
            let lin = cx + dx * (cy + dy * cz);
            let extra = if self.view == VIEW_HISTORY { 0 } else { self.extra[lin] };
            self.haze.push(lin as u32 | ((self.vol[lin] as u32) << LEVEL_SHIFT));
            self.haze.push(self.fwords[i] | ((extra as u32) << 24));
        }
    }

    /// Display voxel -> full sim coordinates (hidden axes from the slice, or the
    /// unfolded digits). Returns false if the voxel is outside the volume.
    pub fn sim_coord(&self, lin: usize, out: &mut [usize; MAX_DIM]) -> bool {
        let [dx, dy, dz] = self.dims;
        if lin >= dx * dy * dz {
            return false;
        }
        let (x, y, z) = (lin % dx, (lin / dx) % dy, lin / (dx * dy));
        let (d, n) = (self.d, self.n);
        match self.view {
            VIEW_HISTORY => {
                out[0] = x;
                out[1] = z;
            }
            VIEW_UNFOLD => {
                let mut r = [x, y, z];
                for k in 0..d {
                    out[k] = r[k % 3] % n;
                    r[k % 3] /= n;
                }
            }
            _ => {
                out[0] = x;
                out[1] = y;
                out[2] = z;
                for a in 3..d {
                    out[a] = self.slice[a] % n;
                }
            }
        }
        true
    }

    /// Amanatides-Woo voxel walk through the display box [0, dims]. Sets `pick_hit`
    /// to the first filled voxel, and `pick_place` to the empty voxel in front of
    /// it (or the entry voxel when nothing is hit).
    pub fn pick(&mut self, origin: [f32; 3], dir: [f32; 3]) {
        self.pick_hit = -1;
        self.pick_place = -1;
        let size = [self.dims[0] as f32, self.dims[1] as f32, self.dims[2] as f32];
        let (mut t_near, mut t_far) = (0.0f32, f32::INFINITY);
        for a in 0..3 {
            if dir[a].abs() < 1e-12 {
                if origin[a] < 0.0 || origin[a] > size[a] {
                    return;
                }
            } else {
                let inv = 1.0 / dir[a];
                let (mut t0, mut t1) = ((0.0 - origin[a]) * inv, (size[a] - origin[a]) * inv);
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
        let max_i = [self.dims[0] as i32 - 1, self.dims[1] as i32 - 1, self.dims[2] as i32 - 1];
        let mut cell = [0i32; 3];
        let mut step = [0i32; 3];
        let mut t_max = [f32::INFINITY; 3];
        let mut t_delta = [f32::INFINITY; 3];
        for a in 0..3 {
            let e = origin[a] + dir[a] * t_near;
            cell[a] = (e.floor() as i32).clamp(0, max_i[a]);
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
        let lin = |c: [i32; 3]| (c[0] as usize + self.dims[0] * (c[1] as usize + self.dims[1] * c[2] as usize)) as i32;
        let entry = cell;
        let mut prev: Option<[i32; 3]> = None;
        loop {
            if self.vol[lin(cell) as usize] != 0 {
                self.pick_hit = lin(cell);
                self.pick_place = prev.map_or(-1, lin);
                return;
            }
            prev = Some(cell);
            let a = if t_max[0] < t_max[1] {
                if t_max[0] < t_max[2] {
                    0
                } else {
                    2
                }
            } else if t_max[1] < t_max[2] {
                1
            } else {
                2
            };
            if t_max[a] > t_far {
                break;
            }
            cell[a] += step[a];
            if cell[a] < 0 || cell[a] > max_i[a] {
                break;
            }
            t_max[a] += t_delta[a];
        }
        self.pick_place = lin(entry);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nd::{NdSim, SHAPE_SOUP};

    fn lively(sim: &mut NdSim) {
        let k = crate::nd::moore(sim.dim()) as u32;
        sim.set_rule_ranges(&[(k * 3 / 13, k * 4 / 13)], &[(k * 2 / 13, k * 5 / 13)]);
    }

    #[test]
    fn unfold_shows_every_cell_once() {
        for d in 3..=7 {
            let mut sim = NdSim::new(d, 3, 1);
            sim.randomize(0.4, SHAPE_SOUP, d as u64);
            let disp = Display::new(&sim, VIEW_UNFOLD, 1);
            let shown = disp.vol().iter().filter(|&&v| v != 0).count();
            assert_eq!(shown, sim.alive(), "d={d}");
            // And sim_coord inverts the layout.
            let mut c = [0usize; MAX_DIM];
            for lin in 0..disp.vol().len() {
                assert!(disp.sim_coord(lin, &mut c));
                assert_eq!(disp.vol()[lin] != 0, sim.cur[sim.index(&c[..d])] != 0, "d={d} lin={lin}");
            }
        }
    }

    #[test]
    fn shadow_levels_follow_hidden_counts() {
        let mut sim = NdSim::new(4, 5, 1);
        sim.clear();
        sim.paint(&[1, 2, 3, 0], 0, true, true, 1.0); // all 5 hidden cells of one shown voxel
        let disp = Display::new(&sim, VIEW_SHADOW, 1);
        let lin = 1 + 5 * (2 + 5 * 3);
        assert_eq!(disp.vol()[lin], LEVEL_CAP);
        assert_eq!(disp.vol().iter().filter(|&&v| v != 0).count(), 1);
    }

    #[test]
    fn history_stacks_generations() {
        let mut sim = NdSim::new(1, 32, 1);
        sim.randomize(0.5, SHAPE_SOUP, 4);
        sim.set_rule_ranges(&[(1, 1)], &[(1, 1)]); // rule 90
        let mut disp = Display::new(&sim, VIEW_HISTORY, 8);
        let first: Vec<u8> = (0..32).map(|x| disp.vol()[x + 32 * 7]).collect();
        sim.step();
        disp.update(&sim, true);
        let moved: Vec<u8> = (0..32).map(|x| disp.vol()[x + 32 * 6]).collect();
        assert_eq!(first, moved);
    }

    #[test]
    fn flow_points_along_a_moving_front() {
        // A slab eight cells thick moving +x one cell per step: the flow inside points +x.
        let mut sim = NdSim::new(3, 24, 1);
        sim.clear();
        let mut disp = Display::new(&sim, VIEW_DIRECT, 1);
        for step in 0..6 {
            sim.cur.fill(0);
            for x in 4 + step..12 + step {
                for z in 0..24 {
                    for y in 0..24 {
                        let i = sim.index(&[x, y, z]);
                        sim.cur[i] = 1;
                    }
                }
            }
            disp.update(&sim, true);
        }
        let i = sim.index(&[13, 12, 12]);
        assert!(disp.vel[0][i] > 0.1, "vx = {}", disp.vel[0][i]);
        assert!(disp.vel[1][i].abs() < 1e-3 && disp.vel[2][i].abs() < 1e-3);
    }

    #[test]
    fn draw_list_is_exposed_cubes_then_dying() {
        let mut sim = NdSim::new(3, 12, 1);
        sim.randomize(0.4, SHAPE_SOUP, 2);
        lively(&mut sim);
        let mut disp = Display::new(&sim, VIEW_DIRECT, 1);
        sim.step();
        disp.update(&sim, true);
        assert_eq!(disp.inst.len(), 2 * (disp.n_live + disp.n_dying));
        for k in 0..disp.n_live {
            assert_eq!(disp.inst[2 * k] & DYING_BIT, 0);
        }
        for k in disp.n_live..disp.n_live + disp.n_dying {
            assert_ne!(disp.inst[2 * k] & DYING_BIT, 0);
        }
        assert!(disp.n_live > 0 && disp.n_live <= sim.alive());
    }

    /// Reference for `build`, one voxel at a time.
    fn naive_list(q: &Display, with_dying: bool) -> Vec<u32> {
        let [dx, dy, dz] = q.dims;
        let (mut live, mut dying) = (Vec::new(), Vec::new());
        for i in 0..dx * dy * dz {
            let c = [i % dx, (i / dx) % dy, i / (dx * dy)];
            let flow = if q.view == VIEW_HISTORY {
                q.hist_word[i]
            } else {
                let f = q.fidx(c[0], c[1], c[2]);
                word(q.vel[0][f], q.vel[1][f], q.vel[2][f], q.extra[i])
            };
            let exposed = (0..3).any(|a| {
                let l = c[a] % q.per[a];
                let st = [1, dx, dx * dy][a];
                l == 0 || l == q.per[a] - 1 || q.vol[i - st] == 0 || q.vol[i + st] == 0
            });
            if q.vol[i] != 0 && exposed {
                live.extend([i as u32 | ((q.vol[i] as u32) << LEVEL_SHIFT), flow]);
            } else if q.vol[i] == 0 && q.prev[i] != 0 && with_dying && q.view != VIEW_HISTORY {
                dying.extend([i as u32 | ((q.prev[i] as u32) << LEVEL_SHIFT) | DYING_BIT, flow]);
            }
        }
        live.extend(dying);
        live
    }

    #[test]
    fn draw_list_matches_naive_in_every_view() {
        let cases = [
            (1usize, 64usize, VIEW_HISTORY),
            (2, 24, VIEW_HISTORY),
            (3, 20, VIEW_DIRECT),
            (3, 70, VIEW_DIRECT), // coarse flow
            (4, 9, VIEW_SLICE),
            (4, 9, VIEW_SHADOW),
            (4, 9, VIEW_UNFOLD),
            (7, 4, VIEW_UNFOLD),
            (9, 4, VIEW_UNFOLD), // projected flow
        ];
        for (d, n, view) in cases {
            let mut sim = NdSim::new(d, n, 1);
            sim.randomize(0.45, SHAPE_SOUP, 3);
            lively(&mut sim);
            let mut q = Display::new(&sim, view, 12);
            for g in 0..5 {
                // Several steps may share one draw list; an edit leaves no dying cubes.
                sim.step();
                q.absorb(&sim, true);
                if g % 2 == 0 {
                    sim.randomize(0.3 + 0.1 * g as f32, SHAPE_SOUP, g);
                }
                sim.step();
                q.absorb(&sim, true);
                q.refresh();
                assert!(q.inst == naive_list(&q, true), "d={d} view={view} gen={g}");
                sim.sparks(9);
                q.update(&sim, false);
                assert!(q.inst == naive_list(&q, false), "d={d} view={view} gen={g} edit");
            }
        }
    }

    #[test]
    fn coarse_and_projected_flow() {
        let cases = [(3usize, 96usize, VIEW_DIRECT, 2usize), (9, 4, VIEW_UNFOLD, 0), (6, 6, VIEW_UNFOLD, 1), (2, 160, VIEW_HISTORY, 1)];
        for (d, n, view, scale) in cases {
            let mut sim = NdSim::new(d, n, 1);
            sim.randomize(0.3, SHAPE_SOUP, 3);
            lively(&mut sim);
            let mut disp = Display::new(&sim, view, 48);
            assert_eq!(disp.flow_scale(), scale, "d={d}");
            assert!(disp.flow_len() <= FLOW_BUDGET);
            for _ in 0..4 {
                sim.step();
                disp.update(&sim, true);
            }
            if d <= 6 {
                let moving = disp.vel[0].iter().filter(|v| v.abs() > 0.01).count();
                assert!(moving > 0, "d={d}: no flow");
            }
            assert_eq!(disp.inst.len(), 2 * (disp.n_live + disp.n_dying));
        }
    }

    #[test]
    fn moving_the_slice_is_not_flow() {
        // Every cell survives and none is born, so nothing moves: only the section changes.
        let mut sim = NdSim::new(4, 8, 1);
        sim.randomize(0.3, SHAPE_SOUP, 5);
        sim.set_rule_ranges(&[], &[(0, 80)]);
        let mut disp = Display::new(&sim, VIEW_SLICE, 1);
        sim.step();
        disp.update(&sim, true);
        disp.set_slice(&sim, 3, 1);
        for _ in 0..3 {
            sim.step();
            disp.update(&sim, true);
            assert!(disp.vel.iter().flatten().all(|&v| v == 0.0), "a still life got a flow");
        }
    }

    #[test]
    fn pick_hits_first_filled_voxel() {
        let mut sim = NdSim::new(3, 12, 0);
        sim.clear();
        let i = sim.index(&[5, 5, 5]);
        sim.cur[i] = 1;
        let mut disp = Display::new(&sim, VIEW_DIRECT, 1);
        disp.update(&sim, false);
        disp.pick([-2.0, 5.5, 5.5], [1.0, 0.0, 0.0]);
        assert_eq!(disp.pick_hit, i as i32);
        assert_eq!(disp.pick_place, sim.index(&[4, 5, 5]) as i32);
    }
}
