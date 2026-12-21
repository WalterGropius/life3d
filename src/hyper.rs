//! Life in hyperbolic 3-space, on the order-5 cubic honeycomb {4,3,5}: cubes
//! whose dihedral angles are 72 degrees, so five meet around every edge and
//! twenty around every vertex. Euclidean space can't hold that many cubes
//! around an edge; H³ can.
//!
//! Geometry is done in the hyperboloid model: points are 4-vectors (x, y, z, t)
//! with <p, p> = x² + y² + z² - t² = -1, and isometries are 4x4 Lorentz
//! matrices. Every cell keeps the matrix that carries the canonical cube
//! (centred on the origin, axis aligned) onto it. The cells are the ones nearest
//! to the origin, grown outwards by reflecting across faces.
//!
//! Neighbours: every cell that touches the cube, even at a single vertex. That
//! is 6 across faces + 24 across edges + 80 across vertices = 110 in an
//! infinite honeycomb. The rule can use all 110 or only the 6 face neighbours.
//! Slots are canonical: slot s of every cell sits at the same place in that
//! cell's own frame, so directions for the flow field are one shared table.
//!
//! Cells near the edge of the generated ball miss some neighbours. In H³ that
//! is most of them (a ball's volume is mostly near its surface), so instead of
//! dropping them the rule scales each cell's live count to a full
//! neighbourhood: the rule sees count * slots / (neighbours that exist). Only
//! cells with fewer than a quarter of their neighbours are "void" (always dead).
//!
//! Flow vectors are stored in each cell's own frame. Moving them to a face
//! neighbour's frame is one of the 48 symmetries of the cube, precomputed.

use crate::display::q8;
use crate::nd::Rng;
use std::collections::{BinaryHeap, HashMap};

type V4 = [f64; 4];
type M4 = [[f64; 4]; 4];

pub const LIN_BITS: u32 = 22;
pub const LEVEL_SHIFT: u32 = 22;
pub const DYING_BIT: u32 = 1 << 29;
pub const FACE_SLOTS: usize = 6;

const FLOW_EMA: f32 = 0.3;
const FLOW_GAIN: f32 = 4.0;

#[inline]
fn mink(a: &V4, b: &V4) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] - a[3] * b[3]
}

fn ident() -> M4 {
    let mut m = [[0.0; 4]; 4];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

fn mul(a: &M4, b: &M4) -> M4 {
    let mut o = [[0.0; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            o[r][c] = (0..4).map(|k| a[r][k] * b[k][c]).sum();
        }
    }
    o
}

fn apply(m: &M4, v: &V4) -> V4 {
    let mut o = [0.0; 4];
    for r in 0..4 {
        o[r] = (0..4).map(|k| m[r][k] * v[k]).sum();
    }
    o
}

/// Inverse of a Lorentz matrix: J Mᵀ J.
pub fn inv(m: &M4) -> M4 {
    let s = |i: usize| if i == 3 { -1.0 } else { 1.0 };
    let mut o = [[0.0; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            o[r][c] = s(r) * m[c][r] * s(c);
        }
    }
    o
}

/// Pure translation along unit spatial direction `u` by hyperbolic distance `eta`.
fn boost(u: [f64; 3], eta: f64) -> M4 {
    let (ch, sh) = (eta.cosh(), eta.sinh());
    let mut m = ident();
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] += (ch - 1.0) * u[r] * u[c];
        }
        m[r][3] = sh * u[r];
        m[3][r] = sh * u[r];
    }
    m[3][3] = ch;
    m
}

const ORIGIN: V4 = [0.0, 0.0, 0.0, 1.0];

/// Half-width of the canonical cube: the distance from its centre to a face.
/// The dihedral angle α of such a cube satisfies cos α = sinh² d; α = 72°.
pub fn inradius() -> f64 {
    (2.0 * std::f64::consts::PI / 5.0).cos().sqrt().asinh()
}

/// Klein-model coordinate of the canonical cube's corners: (±k, ±k, ±k).
pub fn corner_klein() -> f64 {
    inradius().tanh()
}

fn corners() -> [V4; 8] {
    let k = corner_klein();
    let w = 1.0 / (1.0 - 3.0 * k * k).sqrt();
    let mut out = [[0.0; 4]; 8];
    for (i, o) in out.iter_mut().enumerate() {
        let sx = if i & 1 != 0 { 1.0 } else { -1.0 };
        let sy = if i & 2 != 0 { 1.0 } else { -1.0 };
        let sz = if i & 4 != 0 { 1.0 } else { -1.0 };
        *o = [sx * k * w, sy * k * w, sz * k * w, w];
    }
    out
}

/// Reflection across face s (axis s/2, + side for even s).
fn face_reflection(s: usize) -> M4 {
    let d = inradius();
    let mut n = [0.0; 4];
    n[s / 2] = if s % 2 == 0 { d.cosh() } else { -d.cosh() };
    n[3] = d.sinh();
    let jn = [n[0], n[1], n[2], -n[3]];
    let mut m = ident();
    for r in 0..4 {
        for c in 0..4 {
            m[r][c] -= 2.0 * n[r] * jn[c];
        }
    }
    m
}

/// A symmetry of the cube as a signed permutation: (L v)[r] = sign[r] * v[perm[r]].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubeSym {
    pub perm: [u8; 3],
    pub sign: [f32; 3],
}

impl CubeSym {
    fn from_matrix(m: &M4) -> CubeSym {
        let mut perm = [0u8; 3];
        let mut sign = [1f32; 3];
        for r in 0..3 {
            let mut best = 0;
            for c in 1..3 {
                if m[r][c].abs() > m[r][best].abs() {
                    best = c;
                }
            }
            debug_assert!((m[r][best].abs() - 1.0).abs() < 1e-6, "not a cube symmetry: {m:?}");
            perm[r] = best as u8;
            sign[r] = if m[r][best] < 0.0 { -1.0 } else { 1.0 };
        }
        CubeSym { perm, sign }
    }

    #[inline]
    pub fn apply(&self, v: [f32; 3]) -> [f32; 3] {
        [
            self.sign[0] * v[self.perm[0] as usize],
            self.sign[1] * v[self.perm[1] as usize],
            self.sign[2] * v[self.perm[2] as usize],
        ]
    }
}

/// FxHash: a fast, non-cryptographic hasher for the integer keys below.
#[derive(Default)]
struct Fx(u64);
impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_i64(&mut self, v: i64) {
        self.write_u64(v as u64);
    }
}
type FxMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<Fx>>;

/// Spatial hash on hyperboloid points, one unit per bucket. Distinct cell
/// centres are more than 1 apart, so a bucket holds a few points, and a lookup
/// only has to look across a bucket wall when the point is within the
/// tolerance of it.
struct PointIndex {
    map: FxMap<(i64, i64, i64), Vec<u32>>,
}

impl PointIndex {
    const TOL: f64 = 0.05;

    fn find(&self, p: &V4, centres: &[V4]) -> Option<u32> {
        let mut lo = [0i64; 3];
        let mut hi = [0i64; 3];
        for a in 0..3 {
            lo[a] = (p[a] - Self::TOL).floor() as i64;
            hi[a] = (p[a] + Self::TOL).floor() as i64;
        }
        for kz in lo[2]..=hi[2] {
            for ky in lo[1]..=hi[1] {
                for kx in lo[0]..=hi[0] {
                    if let Some(b) = self.map.get(&(kx, ky, kz)) {
                        for &id in b {
                            let c = &centres[id as usize];
                            let e = (c[0] - p[0]).powi(2) + (c[1] - p[1]).powi(2) + (c[2] - p[2]).powi(2);
                            if e < Self::TOL * Self::TOL {
                                return Some(id);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn insert(&mut self, p: &V4, id: u32) {
        let key = (p[0].floor() as i64, p[1].floor() as i64, p[2].floor() as i64);
        self.map.entry(key).or_default().push(id);
    }
}

/// Max-heap entry ordered by smallest t (closest to the origin) first.
struct Pending(f64, M4);
impl PartialEq for Pending {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0
    }
}
impl Eq for Pending {}
impl PartialOrd for Pending {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Pending {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.partial_cmp(&self.0).unwrap_or(std::cmp::Ordering::Equal)
    }
}

pub struct Honeycomb {
    pub mats: Vec<M4>,
    pub centres: Vec<V4>,
    index: PointIndex,
    /// Number of neighbour slots (110), the first 6 are the faces.
    pub k: usize,
    /// adj[i * k + s] = neighbour of i in slot s, or -1 if it was not generated.
    pub adj: Vec<i32>,
    /// Flow direction of each slot, in the cell's own frame (face neighbours have length 1).
    pub dirs: Vec<[f32; 3]>,
    /// Moves a flow vector from face neighbour s of cell i into i's frame.
    pub face_sym: Vec<CubeSym>,
    pub void: Vec<u8>,
    /// Neighbours that exist: over the 6 faces, and over all k slots.
    pub deg_face: Vec<u8>,
    pub deg_all: Vec<u8>,
}

impl Honeycomb {
    pub fn build(cap: usize) -> Honeycomb {
        let cap = cap.clamp(64, 1 << LIN_BITS);
        let refl: Vec<M4> = (0..6).map(face_reflection).collect();
        let mut mats = Vec::with_capacity(cap);
        let mut centres: Vec<V4> = Vec::with_capacity(cap);
        let mut index = PointIndex { map: FxMap::default() };
        let mut heap = BinaryHeap::new();
        heap.push(Pending(1.0, ident()));
        while let Some(Pending(_, m)) = heap.pop() {
            if mats.len() >= cap {
                break;
            }
            let c = apply(&m, &ORIGIN);
            if index.find(&c, &centres).is_some() {
                continue;
            }
            let id = mats.len() as u32;
            index.insert(&c, id);
            centres.push(c);
            mats.push(m);
            for r in &refl {
                let m2 = mul(&m, r);
                let c2 = apply(&m2, &ORIGIN);
                if index.find(&c2, &centres).is_none() {
                    heap.push(Pending(c2[3], m2));
                }
            }
        }

        // Canonical neighbour slots: cells sharing at least one corner with cell 0.
        let cs = corners();
        let mut offsets: Vec<V4> = Vec::new();
        for (j, m) in mats.iter().enumerate().skip(1) {
            if centres[j][3] > 8.0 {
                continue;
            }
            let touches = cs.iter().any(|v| {
                let w = apply(m, v);
                cs.iter().any(|u| (0..4).map(|a| (u[a] - w[a]).powi(2)).sum::<f64>() < 1e-8)
            });
            if touches {
                offsets.push(centres[j]);
            }
        }
        let face: Vec<V4> = refl.iter().map(|r| apply(r, &ORIGIN)).collect();
        offsets.retain(|o| !face.iter().any(|f| (0..4).all(|a| (f[a] - o[a]).abs() < 1e-6)));
        offsets.sort_by(|a, b| {
            let ka = (a[3], a[0], a[1], a[2]);
            let kb = (b[3], b[0], b[1], b[2]);
            ka.partial_cmp(&kb).unwrap()
        });
        let mut slots = face;
        slots.extend(offsets);
        let k = slots.len();
        let unit = 2.0 * inradius();
        let dirs: Vec<[f32; 3]> = slots
            .iter()
            .map(|o| {
                let l = (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt();
                let s = o[3].acosh() / unit / l;
                [(o[0] * s) as f32, (o[1] * s) as f32, (o[2] * s) as f32]
            })
            .collect();

        let n = mats.len();
        let mut adj = vec![-1i32; n * k];
        let mut void = vec![0u8; n];
        let mut face_sym = vec![CubeSym { perm: [0, 1, 2], sign: [1.0; 3] }; n * FACE_SLOTS];
        let back: Vec<M4> = slots[..FACE_SLOTS]
            .iter()
            .map(|o| {
                let l = (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt();
                inv(&boost([o[0] / l, o[1] / l, o[2] / l], o[3].acosh()))
            })
            .collect();
        for i in 0..n {
            let mi = mats[i];
            let mi_inv = inv(&mi);
            for (s, o) in slots.iter().enumerate() {
                let p = apply(&mi, o);
                match index.find(&p, &centres) {
                    Some(j) => {
                        adj[i * k + s] = j as i32;
                        if s < FACE_SLOTS {
                            let t = mul(&mi_inv, &mats[j as usize]);
                            face_sym[i * FACE_SLOTS + s] = CubeSym::from_matrix(&mul(&back[s], &t));
                        }
                    }
                    None => {}
                }
            }
        }
        let count = |i: usize, m: usize| adj[i * k..i * k + m].iter().filter(|&&j| j >= 0).count() as u8;
        let deg_face: Vec<u8> = (0..n).map(|i| count(i, FACE_SLOTS)).collect();
        let deg_all: Vec<u8> = (0..n).map(|i| count(i, k)).collect();
        for i in 0..n {
            void[i] = ((deg_all[i] as usize) * 4 < k || deg_face[i] < 3) as u8;
        }
        Honeycomb { mats, centres, index, k, adj, dirs, face_sym, void, deg_face, deg_all }
    }

    pub fn len(&self) -> usize {
        self.mats.len()
    }

    /// Cell whose centre is nearest to hyperboloid point `p` (scans every cell).
    pub fn nearest(&self, p: &V4) -> usize {
        let mut best = 0;
        let mut bd = f64::INFINITY;
        for (i, c) in self.centres.iter().enumerate() {
            let d = -mink(c, p);
            if d < bd {
                bd = d;
                best = i;
            }
        }
        best
    }

    /// For moving the world by g = M_k⁻¹ (so cell k lands on cell 0): where every
    /// cell goes, and the cube symmetry that carries its frame along.
    pub fn remap(&self, k: usize) -> (Vec<i32>, Vec<CubeSym>) {
        let g = inv(&self.mats[k]);
        let n = self.len();
        let mut to = vec![-1i32; n];
        let mut sym = vec![CubeSym { perm: [0, 1, 2], sign: [1.0; 3] }; n];
        for j in 0..n {
            let gm = mul(&g, &self.mats[j]);
            let c = apply(&gm, &ORIGIN);
            if let Some(p) = self.index.find(&c, &self.centres) {
                to[j] = p as i32;
                sym[j] = CubeSym::from_matrix(&mul(&inv(&self.mats[p as usize]), &gm));
            }
        }
        (to, sym)
    }
}

pub struct HyperSim {
    pub hc: Honeycomb,
    /// Neighbour slots the rule counts: 6 (faces) or all k.
    rule_slots: usize,
    birth: Vec<u8>,
    survive: Vec<u8>,
    pub cur: Vec<u8>,
    nxt: Vec<u8>,
    /// Living neighbours of every cell, for `step`.
    count: Vec<u8>,
    rho: [Vec<f32>; 3],
    ri: usize,
    pub vel: Vec<[f32; 3]>,
    tmp: Vec<[f32; 3]>,
    alive: usize,
    interior: usize,
    generation: u32,
    rng: Rng,
    pub inst: Vec<u32>,
    pub n_live: usize,
    pub n_dying: usize,
    pub haze: Vec<u32>,
    /// Draw list out of date: rebuild it with (true) or without the dying cells.
    stale: Option<bool>,
    /// Change of density over two steps; the extra last entry stands for missing neighbours.
    delta: Vec<f32>,
    /// Column-major f32 copy of every cell's matrix, for the GPU.
    pub mats32: Vec<f32>,
    /// Row-major f64 matrix handed to the page by `mat64`.
    pub mat64: [f64; 16],
}

impl HyperSim {
    pub fn new(cap: usize, seed: u64) -> Self {
        let hc = Honeycomb::build(cap);
        let n = hc.len();
        let mut mats32 = Vec::with_capacity(n * 16);
        for m in &hc.mats {
            for c in 0..4 {
                for r in 0..4 {
                    mats32.push(m[r][c] as f32);
                }
            }
        }
        let interior = hc.void.iter().filter(|&&v| v == 0).count();
        let k = hc.k;
        let mut s = HyperSim {
            hc,
            rule_slots: k,
            birth: vec![0; k + 1],
            survive: vec![0; k + 1],
            cur: vec![0; n],
            nxt: vec![0; n],
            count: vec![0; n],
            rho: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            ri: 0,
            vel: vec![[0.0; 3]; n],
            tmp: vec![[0.0; 3]; n],
            alive: 0,
            interior,
            generation: 0,
            rng: Rng::new(seed),
            inst: Vec::new(),
            n_live: 0,
            n_dying: 0,
            haze: Vec::new(),
            stale: None,
            delta: vec![0.0; n + 1],
            mats32,
            mat64: [0.0; 16],
        };
        s.build(false);
        s
    }

    pub fn len(&self) -> usize {
        self.hc.len()
    }
    pub fn slots(&self) -> usize {
        self.hc.k
    }
    pub fn rule_slots(&self) -> usize {
        self.rule_slots
    }
    pub fn alive(&self) -> usize {
        self.alive
    }
    pub fn interior(&self) -> usize {
        self.interior
    }
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// `faces_only`: count the 6 face neighbours instead of all of them.
    pub fn set_neighbourhood(&mut self, faces_only: bool) {
        self.rule_slots = if faces_only { FACE_SLOTS } else { self.hc.k };
    }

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
    }

    fn count_alive(&mut self) {
        self.alive = self.cur.iter().filter(|&&c| c != 0).count();
    }

    pub fn step(&mut self) {
        let (k, ks) = (self.hc.k, self.rule_slots);
        // Neighbours are mutual, so the few living cells can report to theirs.
        self.count.fill(0);
        for (i, &c) in self.cur.iter().enumerate() {
            if c != 0 {
                for &j in &self.hc.adj[i * k..i * k + ks] {
                    if j >= 0 {
                        self.count[j as usize] += 1;
                    }
                }
            }
        }
        let mut alive = 0;
        for i in 0..self.len() {
            if self.hc.void[i] != 0 {
                self.nxt[i] = 0;
                continue;
            }
            let mut nb = self.count[i] as usize;
            let deg = if ks == FACE_SLOTS { self.hc.deg_face[i] } else { self.hc.deg_all[i] } as usize;
            if deg != ks {
                nb = (nb * ks + deg / 2) / deg;
            }
            let c = self.cur[i];
            let ok = if c != 0 { self.survive[nb] } else { self.birth[nb] };
            let v = if ok == 0 {
                0
            } else if c != 0 {
                c.saturating_add(1)
            } else {
                1
            };
            alive += (v != 0) as usize;
            self.nxt[i] = v;
        }
        std::mem::swap(&mut self.cur, &mut self.nxt);
        self.alive = alive;
        self.generation = self.generation.wrapping_add(1);
        self.ri = (self.ri + 1) % 3;
        self.fill_rho();
        self.flow();
        self.stale = Some(true);
    }

    /// Bring `inst` and `haze` up to date after steps and edits.
    pub fn refresh(&mut self) {
        if let Some(with_dying) = self.stale.take() {
            self.build(with_dying);
        }
    }

    fn fill_rho(&mut self) {
        for (r, &c) in self.rho[self.ri].iter_mut().zip(&self.cur) {
            *r = (c != 0) as u8 as f32;
        }
    }

    fn flow(&mut self) {
        let k = self.hc.k;
        let g = FLOW_GAIN * FLOW_EMA / k as f32;
        let now = &self.rho[self.ri];
        let old = &self.rho[(self.ri + 1) % 3];
        let n = self.len();
        for ((d, &a), &b) in self.delta.iter_mut().zip(now).zip(old) {
            *d = a - b;
        }
        for i in 0..n {
            if self.hc.void[i] != 0 {
                self.vel[i] = [0.0; 3];
                continue;
            }
            let mut m = [0.0f32; 3];
            for (&j, u) in self.hc.adj[i * k..(i + 1) * k].iter().zip(&self.hc.dirs) {
                let dl = self.delta[(j as u32 as usize).min(n)]; // -1 lands on the zero at the end
                m[0] += dl * u[0];
                m[1] += dl * u[1];
                m[2] += dl * u[2];
            }
            let v = &mut self.vel[i];
            for a in 0..3 {
                v[a] = v[a] * (1.0 - FLOW_EMA) + m[a] * g;
            }
        }
        for _ in 0..2 {
            for i in 0..n {
                let own = self.vel[i];
                let mut s = [0.0f32; 3];
                for f in 0..FACE_SLOTS {
                    let j = self.hc.adj[i * k + f];
                    let w = if j < 0 || self.hc.void[j as usize] != 0 {
                        own
                    } else {
                        self.hc.face_sym[i * FACE_SLOTS + f].apply(self.vel[j as usize])
                    };
                    s[0] += w[0];
                    s[1] += w[1];
                    s[2] += w[2];
                }
                let w = 0.6 / FACE_SLOTS as f32;
                self.tmp[i] = [own[0] * 0.4 + s[0] * w, own[1] * 0.4 + s[1] * w, own[2] * 0.4 + s[2] * w];
            }
            std::mem::swap(&mut self.vel, &mut self.tmp);
        }
    }

    fn word(&self, i: usize) -> u32 {
        let v = self.vel[i];
        q8(v[0]) | (q8(v[1]) << 8) | (q8(v[2]) << 16)
    }

    /// Rebuild the draw list: exposed live cells, then cells that just died, and the haze list.
    fn build(&mut self, with_dying: bool) {
        let k = self.hc.k;
        let mut inst = std::mem::take(&mut self.inst);
        inst.clear();
        let mut dying = Vec::new();
        for i in 0..self.len() {
            let c = self.cur[i];
            if c != 0 {
                let exposed = self.hc.adj[i * k..i * k + FACE_SLOTS]
                    .iter()
                    .any(|&j| j < 0 || self.cur[j as usize] == 0);
                if exposed {
                    inst.push(i as u32 | ((c.min(127) as u32) << LEVEL_SHIFT));
                    inst.push(self.word(i));
                }
            } else if with_dying && self.nxt[i] != 0 {
                dying.push(i as u32 | ((self.nxt[i].min(127) as u32) << LEVEL_SHIFT) | DYING_BIT);
                dying.push(self.word(i));
            }
        }
        self.n_live = inst.len() / 2;
        self.n_dying = dying.len() / 2;
        inst.extend_from_slice(&dying);
        self.inst = inst;
        self.haze.clear();
        for i in 0..self.len() {
            let v = self.vel[i];
            if v[0] * v[0] + v[1] * v[1] + v[2] * v[2] > 0.05 * 0.05 {
                self.haze.push(i as u32 | ((self.cur[i].min(127) as u32) << LEVEL_SHIFT));
                self.haze.push(self.word(i));
            }
        }
    }

    fn after_edit(&mut self, reset_flow: bool) {
        self.count_alive();
        self.fill_rho();
        if reset_flow {
            let cur = self.rho[self.ri].clone();
            for r in &mut self.rho {
                r.copy_from_slice(&cur);
            }
            for v in &mut self.vel {
                *v = [0.0; 3];
            }
        }
        self.nxt.fill(0);
        self.stale = Some(false);
    }

    /// Random fill of the cells within `radius` (hyperbolic distance) of the origin.
    pub fn randomize(&mut self, density: f32, radius: f32, seed: u64) {
        let mut rng = Rng::new(seed);
        let ch = (radius as f64).cosh();
        for i in 0..self.len() {
            let inside = self.hc.void[i] == 0 && self.hc.centres[i][3] <= ch;
            self.cur[i] = (inside && rng.next_f32() < density) as u8;
        }
        self.generation = 0;
        self.after_edit(true);
    }

    pub fn clear(&mut self) {
        self.cur.fill(0);
        self.generation = 0;
        self.after_edit(true);
    }

    /// Paint or erase the cells within `radius` face-steps of `cell`.
    pub fn paint(&mut self, cell: usize, radius: u32, on: bool, fill: f32) {
        if cell >= self.len() {
            return;
        }
        let k = self.hc.k;
        let mut depth = HashMap::new();
        depth.insert(cell, 0u32);
        let mut queue = vec![cell];
        let mut h = 0;
        while h < queue.len() {
            let i = queue[h];
            h += 1;
            let d = depth[&i];
            if self.hc.void[i] == 0 {
                if !on {
                    self.cur[i] = 0;
                } else if self.cur[i] == 0 && (fill >= 1.0 || self.rng.next_f32() < fill) {
                    self.cur[i] = 1;
                }
            }
            if d < radius {
                for s in 0..FACE_SLOTS {
                    let j = self.hc.adj[i * k + s];
                    if j >= 0 && !depth.contains_key(&(j as usize)) {
                        depth.insert(j as usize, d + 1);
                        queue.push(j as usize);
                    }
                }
            }
        }
        self.after_edit(false);
    }

    pub fn sparks(&mut self, count: usize) {
        for _ in 0..count {
            let i = self.rng.below(self.len());
            if self.hc.void[i] == 0 && self.cur[i] == 0 {
                self.cur[i] = 1;
            }
        }
        self.after_edit(false);
    }

    pub fn random_cell(&mut self) -> usize {
        loop {
            let i = self.rng.below(self.len());
            if self.hc.void[i] == 0 {
                return i;
            }
        }
    }

    /// Re-anchor on cell k: its content moves to cell 0, everything else follows
    /// (what falls off the generated region is lost). The page multiplies its
    /// view matrix by M_k (see `load_mat`) so the picture does not jump.
    pub fn recenter(&mut self, k: usize) {
        if k == 0 || k >= self.len() {
            return;
        }
        let (to, sym) = self.hc.remap(k);
        let n = self.len();
        let mut cur = vec![0u8; n];
        let mut vel = vec![[0.0f32; 3]; n];
        let mut rho: [Vec<f32>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        for j in 0..n {
            let p = to[j];
            if p < 0 || self.hc.void[p as usize] != 0 {
                continue;
            }
            let p = p as usize;
            cur[p] = self.cur[j];
            vel[p] = sym[j].apply(self.vel[j]);
            for r in 0..3 {
                rho[r][p] = self.rho[r][j];
            }
        }
        self.cur = cur;
        self.vel = vel;
        self.rho = rho;
        self.count_alive();
        self.nxt.fill(0);
        self.stale = Some(false);
    }

    /// Copy cell k's matrix (row-major f64) into `mat64`.
    pub fn load_mat(&mut self, k: usize) {
        let m = &self.hc.mats[k.min(self.len() - 1)];
        for r in 0..4 {
            for c in 0..4 {
                self.mat64[r * 4 + c] = m[r][c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_has_72_degree_dihedral_angles() {
        let d = inradius();
        // Normals of two adjacent faces: cos(angle between normals) = -sinh² d.
        let a = [d.cosh(), 0.0, 0.0, d.sinh()];
        let b = [0.0, d.cosh(), 0.0, d.sinh()];
        let dihedral = std::f64::consts::PI - mink(&a, &b).acos();
        assert!((dihedral.to_degrees() - 72.0).abs() < 1e-9);
    }

    #[test]
    fn honeycomb_neighbourhoods() {
        let hc = Honeycomb::build(4000);
        assert_eq!(hc.k, 110, "6 face + 24 edge + 80 vertex neighbours");
        // Matrices stay Lorentz and map the canonical cube onto distinct cells.
        for m in hc.mats.iter().step_by(97) {
            let mi = inv(m);
            let p = mul(&mi, m);
            for r in 0..4 {
                for c in 0..4 {
                    assert!((p[r][c] - if r == c { 1.0 } else { 0.0 }).abs() < 1e-8);
                }
            }
        }
        let live = hc.void.iter().filter(|&&v| v == 0).count();
        let full = hc.deg_all.iter().filter(|&&d| d as usize == hc.k).count();
        assert!(full > 20 && live > hc.len() / 5, "full {full} usable {live}");
        // Adjacency is symmetric.
        for i in 0..hc.len() {
            for s in 0..hc.k {
                let j = hc.adj[i * hc.k + s];
                if j >= 0 {
                    let j = j as usize;
                    assert!(hc.adj[j * hc.k..(j + 1) * hc.k].contains(&(i as i32)));
                }
            }
        }
        // Exactly 20 cubes around every vertex of cell 0 (icosahedral vertex figure).
        let cs = corners();
        let mut around = 0;
        for m in &hc.mats {
            for v in &cs {
                let w = apply(m, v);
                if (0..4).map(|a| (w[a] - cs[0][a]).powi(2)).sum::<f64>() < 1e-8 {
                    around += 1;
                }
            }
        }
        assert_eq!(around, 20);
    }

    #[test]
    fn face_symmetry_round_trips() {
        let hc = Honeycomb::build(3000);
        let k = hc.k;
        for i in 0..hc.len() {
            for s in 0..FACE_SLOTS {
                let j = hc.adj[i * k + s];
                if j < 0 {
                    continue;
                }
                let j = j as usize;
                // The slot of i as seen from j, and the symmetry back, must invert each other.
                let back = (0..FACE_SLOTS).find(|&t| hc.adj[j * k + t] == i as i32).unwrap();
                let v = [0.3f32, -0.7, 1.1];
                let w = hc.face_sym[j * FACE_SLOTS + back].apply(hc.face_sym[i * FACE_SLOTS + s].apply(v));
                for a in 0..3 {
                    assert!((w[a] - v[a]).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn recenter_moves_content_and_keeps_counts_near_the_middle() {
        let mut s = HyperSim::new(6000, 1);
        s.clear();
        // One live cell next to the origin; recentre on it: it must land on cell 0.
        let k = s.hc.adj[s.hc.k] as usize; // face neighbour 0 of cell 1
        let k = if k == 0 { s.hc.adj[0] as usize } else { k };
        s.cur[k] = 5;
        s.recenter(k);
        assert_eq!(s.cur[0], 5);
        assert_eq!(s.alive(), 1);
    }

    #[test]
    fn sparks_leave_living_cells_alone() {
        let mut s = HyperSim::new(3000, 1);
        s.randomize(1.0, 99.0, 1);
        s.cur.iter_mut().filter(|c| **c != 0).for_each(|c| *c = 9);
        s.sparks(200);
        assert!(s.cur.iter().all(|&c| c == 0 || c == 9), "a spark reset a living cell's age");
    }

    #[test]
    fn steps_and_builds() {
        let mut s = HyperSim::new(3000, 1);
        let k = s.slots() as u32;
        s.set_rule_ranges(&[(k / 5, k / 4)], &[(k / 8, k / 3)]);
        s.randomize(0.3, 3.0, 9);
        for _ in 0..5 {
            s.step();
            s.refresh();
            assert_eq!(s.inst.len(), 2 * (s.n_live + s.n_dying));
            assert!(s.alive() <= s.interior());
        }
    }
}

#[cfg(test)]
mod stats {
    #[test]
    #[ignore]
    fn print_shell_stats() {
        for cap in [4000, 12000, 30000, 60000] {
            let t = std::time::Instant::now();
            let hc = super::Honeycomb::build(cap);
            let live = hc.void.iter().filter(|&&v| v == 0).count();
            let full = hc.deg_all.iter().filter(|&&d| d as usize == hc.k).count();
            let rmax = hc.centres.last().unwrap()[3].acosh();
            eprintln!("cap {cap}: usable {live}, full {full}, radius {rmax:.2}, {:?}", t.elapsed());
        }
    }
}
