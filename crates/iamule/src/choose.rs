//! Which pieces a node takes and which it drops (design 5.3 and 5.6). Pure functions.
//!
//! `choose`, in order:
//! 1. whole layers nobody covers (trunk with all its experts), contiguous, starting at
//!    the first uncovered layer, or extending the node's own trunk tramo;
//! 2. if not even one whole layer fits, become a helper: take, in one contiguous range
//!    of experts, those missing from layers whose trunk another node already holds;
//! 3. with everything covered, duplicate what the network replicates least, within
//!    the spare part of the budget ([`Budget`]).
//!
//! A node that announced the same thing just before this one (a rival with a lower
//! `PeerId`) counts as already covering it: the higher `PeerId` yields.
//!
//! `shed`, in order: pieces replicated most in the network, then helper pieces, then the
//! trunks at the ends of the trunk tramo, until the node fits in its budget. It drops
//! the only copy of a piece if it must: the tester's PC wins. `shed_spares` gives back
//! duplicates alone, never the only copy of a piece.
//!
//! Contract: `coverage` is built from the network EXCLUDING the node and its `rivals`
//! (passed separately); `mine` is what the node holds before the pick; the tie-break only
//! acts on intent before loading. Only holdings of the planned model count, and results
//! are labelled with it. Rule 3 runs only when every layer is covered.
//!
//! The budget is in bytes of piece weights as `Layout::piece_bytes` reports them. `Ends`
//! belongs to the client and never counts. Results stay representable: at most one trunk
//! tramo (contiguous layers) plus helper tramos (contiguous layers and experts).
//!
//! After them, apart and not seen by them, `disk_tramos` (design 5.1 and 5.3): whole
//! layers nobody holds in RAM nor on disk, which the node runs reading them from disk.
//! At most two disk tramos per node glued to its trunk tramo, one right before it and
//! one right after (one anywhere if it has none), and one detached from it where no
//! node glued to the gap runs it.

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

use iamule_model::layout::{Layout, PieceId};
use iamule_net::{Holdings, PeerId, Tramo};

use crate::chain::runs;

/// How many times the network covers each piece of one model, not counting this node
/// nor its `rivals` (those are passed to `choose` separately). Holdings of another
/// model are ignored.
#[derive(Debug, Clone, Default)]
pub struct Coverage {
    model: String,
    counts: HashMap<PieceId, u32>,
}

impl Coverage {
    pub fn from_network<'a>(
        layout: &Layout,
        model: &str,
        others: impl Iterator<Item = &'a Holdings>,
    ) -> Self {
        let mut c = Self {
            model: model.to_string(),
            counts: HashMap::new(),
        };
        for h in others {
            c.add(layout, h);
        }
        c
    }

    /// Counts one more holder (each piece once per holder); ignores other models.
    pub fn add(&mut self, layout: &Layout, h: &Holdings) {
        if h.model != self.model {
            return;
        }
        for p in pieces_of(layout, &h.tramos) {
            *self.counts.entry(p).or_insert(0) += 1;
        }
    }

    /// Counts the holders of `other` too.
    fn merge(&mut self, other: &Coverage) {
        for (p, n) in &other.counts {
            *self.counts.entry(*p).or_insert(0) += n;
        }
    }

    pub fn count(&self, id: &PieceId) -> u32 {
        self.counts.get(id).copied().unwrap_or(0)
    }
}

fn clamp(r: &Range<u32>, max: u32) -> Range<u32> {
    let end = r.end.min(max);
    r.start.min(end)..end
}

/// Drops what holds nothing and trims ranges to the model.
fn normalize(layout: &Layout, tramos: Vec<Tramo>) -> Vec<Tramo> {
    tramos
        .into_iter()
        .map(|t| Tramo {
            layers: clamp(&t.layers, layout.layers),
            trunk: t.trunk,
            experts: clamp(&t.experts, layout.experts),
        })
        .filter(|t| !t.layers.is_empty() && (t.trunk || !t.experts.is_empty()))
        .collect()
}

/// Whether the model has piece `p`: a dense layer, such as GLM's first, has no
/// experts, whatever expert range a tramo over it names.
fn exists(layout: &Layout, p: &PieceId) -> bool {
    layout.pieces.contains_key(p)
}

/// The experts of `ex` that `layer` has.
fn experts_of(layout: &Layout, layer: u32, ex: Range<u32>) -> impl Iterator<Item = PieceId> + '_ {
    ex.map(move |expert| PieceId::Expert { layer, expert })
        .filter(|p| exists(layout, p))
}

/// Every piece a set of tramos holds (never `Ends`).
fn pieces_of(layout: &Layout, tramos: &[Tramo]) -> BTreeSet<PieceId> {
    let mut set = BTreeSet::new();
    for t in tramos {
        let layers = clamp(&t.layers, layout.layers);
        let experts = clamp(&t.experts, layout.experts);
        for layer in layers {
            if t.trunk {
                set.insert(PieceId::Trunk(layer));
            }
            set.extend(experts_of(layout, layer, experts.clone()));
        }
    }
    set
}

/// Every piece `h` holds of its model (never `Ends`).
pub fn pieces(layout: &Layout, h: &Holdings) -> BTreeSet<PieceId> {
    pieces_of(layout, &h.tramos)
}

/// Bytes of the pieces `h` holds, as `Layout::piece_bytes` counts them.
pub fn bytes(layout: &Layout, h: &Holdings) -> u64 {
    cost(layout, &pieces(layout, h))
}

fn cost(layout: &Layout, set: &BTreeSet<PieceId>) -> u64 {
    set.iter().map(|p| layout.piece_bytes(p)).sum()
}

/// What `choose` may spend, in piece bytes: all of `cover` on pieces the network lacks
/// (rules 1 and 2), but duplicates (rule 3) only while the total stays within `spare`.
/// An automatic node keeps the difference for caches (design 5.2.1 of plan 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub cover: u64,
    pub spare: u64,
}

#[cfg(test)]
impl Budget {
    /// The same budget for every rule.
    pub fn flat(bytes: u64) -> Self {
        Self {
            cover: bytes,
            spare: bytes,
        }
    }
}

/// A selection being grown: the tramos so far and the pieces they hold.
struct Sel<'a> {
    layout: &'a Layout,
    cov: Coverage,
    budget: u64,
    /// The total duplicates may take it to (rule 3).
    spare: u64,
    tramos: Vec<Tramo>,
    have: BTreeSet<PieceId>,
    used: u64,
}

impl<'a> Sel<'a> {
    fn new(layout: &'a Layout, cov: Coverage, budget: Budget, tramos: Vec<Tramo>) -> Self {
        let mut s = Sel {
            layout,
            cov,
            budget: budget.cover,
            spare: budget.spare.min(budget.cover),
            tramos: normalize(layout, tramos),
            have: BTreeSet::new(),
            used: 0,
        };
        s.refresh();
        s
    }

    fn refresh(&mut self) {
        self.have = pieces_of(self.layout, &self.tramos);
        self.used = cost(self.layout, &self.have);
    }

    /// Times the piece is covered, counting this node's own selection.
    fn cnt(&self, p: &PieceId) -> u32 {
        self.cov.count(p) + u32::from(self.have.contains(p))
    }

    fn room(&self) -> u64 {
        self.budget.saturating_sub(self.used)
    }

    /// Room left for duplicates.
    fn spare_room(&self) -> u64 {
        self.spare.saturating_sub(self.used)
    }

    fn trunk_idx(&self) -> Option<usize> {
        self.tramos.iter().position(|t| t.trunk)
    }

    /// Bytes still to take for `layer`: its trunk and the experts in `ex`.
    fn layer_cost(&self, layer: u32, ex: &Range<u32>) -> u64 {
        let mut total = 0;
        let mut add = |p: PieceId| {
            if !self.have.contains(&p) {
                total += self.layout.piece_bytes(&p);
            }
        };
        add(PieceId::Trunk(layer));
        experts_of(self.layout, layer, ex.clone()).for_each(add);
        total
    }

    /// Coverage of every piece of a whole layer (trunk and all its experts).
    fn layer_score(&self, layer: u32, ex: &Range<u32>) -> u64 {
        std::iter::once(PieceId::Trunk(layer))
            .chain(experts_of(self.layout, layer, ex.clone()))
            .map(|p| u64::from(self.cnt(&p)))
            .sum()
    }

    /// Rule 1: whole layers nobody covers.
    fn uncovered_layers(&mut self) -> bool {
        let layers = self.layout.layers;
        match self.trunk_idx() {
            None => {
                let ex = 0..self.layout.experts;
                let room = self.room();
                // Maximal runs of uncovered layers; for each, how many layers from its
                // start fit in the budget. Best: most layers newly covered, then the
                // run that starts where coverage ends, then the lowest layer.
                let mut best: Option<(u32, bool, u32, u32)> = None; // (gain, adjacent, start, end)
                let mut l = 0;
                while l < layers {
                    if self.cnt(&PieceId::Trunk(l)) != 0 {
                        l += 1;
                        continue;
                    }
                    let start = l;
                    while l < layers && self.cnt(&PieceId::Trunk(l)) == 0 {
                        l += 1;
                    }
                    let mut end = start;
                    let mut spent = 0;
                    while end < l {
                        let c = self.layer_cost(end, &ex);
                        if spent + c > room {
                            break;
                        }
                        spent += c;
                        end += 1;
                    }
                    let gain = end - start;
                    let adjacent = start > 0;
                    if gain > 0
                        && best.is_none_or(|(g, adj, _, _)| {
                            gain > g || (gain == g && adjacent && !adj)
                        })
                    {
                        best = Some((gain, adjacent, start, end));
                    }
                }
                let Some((_, _, start, end)) = best else {
                    return false;
                };
                self.tramos.insert(
                    0,
                    Tramo {
                        layers: start..end,
                        trunk: true,
                        experts: ex,
                    },
                );
                self.refresh();
                true
            }
            Some(i) => {
                let t = self.tramos[i].clone();
                let ex = clamp(&t.experts, self.layout.experts);
                let (a, b) = (t.layers.start, t.layers.end);
                if b < layers
                    && self.cnt(&PieceId::Trunk(b)) == 0
                    && self.layer_cost(b, &ex) <= self.room()
                {
                    self.tramos[i].layers = a..b + 1;
                } else if a > 0
                    && self.cnt(&PieceId::Trunk(a - 1)) == 0
                    && self.layer_cost(a - 1, &ex) <= self.room()
                {
                    self.tramos[i].layers = a - 1..b;
                } else {
                    return false;
                }
                self.refresh();
                true
            }
        }
    }

    /// Rule 2: experts missing from layers whose trunk someone holds.
    fn missing_experts(&mut self) -> bool {
        let elig = self.eligibility(|s, _, p| s.cnt(p) == 0);
        self.take_helper(&elig, self.room())
    }

    /// `elig[layer][expert]`: the expert exists (a dense layer, such as GLM's
    /// first, has none), is not mine, its layer's trunk is held by someone, and
    /// `extra` accepts it.
    fn eligibility(&self, extra: impl Fn(&Self, u32, &PieceId) -> bool) -> Vec<Vec<bool>> {
        (0..self.layout.layers)
            .map(|layer| {
                let trunk_held = self.cnt(&PieceId::Trunk(layer)) > 0;
                (0..self.layout.experts)
                    .map(|expert| {
                        let p = PieceId::Expert { layer, expert };
                        trunk_held
                            && exists(self.layout, &p)
                            && !self.have.contains(&p)
                            && extra(self, layer, &p)
                    })
                    .collect()
            })
            .collect()
    }

    /// Takes one helper tramo out of the eligible experts: the first layer with any, its
    /// longest run of experts, extended over the following layers that also allow it,
    /// then shrunk (experts first, then layers) until it fits in `room`.
    fn take_helper(&mut self, elig: &[Vec<bool>], room: u64) -> bool {
        let layers = self.layout.layers;
        let Some(l0) = (0..layers).find(|&l| elig[l as usize].iter().any(|&b| b)) else {
            return false;
        };
        let row = &elig[l0 as usize];
        let (mut start, mut len) = (0usize, 0usize);
        let mut i = 0;
        while i < row.len() {
            if row[i] {
                let j = (i..row.len()).find(|&j| !row[j]).unwrap_or(row.len());
                if j - i > len {
                    start = i;
                    len = j - i;
                }
                i = j;
            } else {
                i += 1;
            }
        }
        let (start, len) = (start as u32, len as u32);
        let mut l1 = l0 + 1;
        while l1 < layers && (start..start + len).all(|e| elig[l1 as usize][e as usize]) {
            l1 += 1;
        }
        let rect = |ls: Range<u32>, es: Range<u32>| -> u64 {
            ls.flat_map(|layer| {
                es.clone()
                    .map(move |expert| PieceId::Expert { layer, expert })
            })
            .map(|p| self.layout.piece_bytes(&p))
            .sum()
        };
        let mut pick = (1..=len)
            .rev()
            .map(|w| (l0..l1, start..start + w))
            .find(|(ls, es)| rect(ls.clone(), es.clone()) <= room);
        if pick.is_none() {
            pick = (1..l1 - l0)
                .rev()
                .map(|n| (l0..l0 + n, start..start + 1))
                .find(|(ls, es)| rect(ls.clone(), es.clone()) <= room);
        }
        let Some((ls, es)) = pick else {
            return false;
        };
        let merged = self.tramos.iter_mut().find(|t| {
            !t.trunk && t.layers == ls && (t.experts.end == es.start || es.end == t.experts.start)
        });
        match merged {
            Some(t) => t.experts = t.experts.start.min(es.start)..t.experts.end.max(es.end),
            None => self.tramos.push(Tramo {
                layers: ls,
                trunk: false,
                experts: es,
            }),
        }
        self.refresh();
        true
    }

    /// Rule 3: everything is covered, so duplicate what is replicated least.
    fn duplicate(&mut self) -> bool {
        let layers = self.layout.layers;
        // Only when everything is covered.
        if (0..layers).any(|l| self.cnt(&PieceId::Trunk(l)) == 0) {
            return false;
        }
        let all = 0..self.layout.experts;
        match self.trunk_idx() {
            Some(i) => {
                let t = self.tramos[i].clone();
                let ex = clamp(&t.experts, self.layout.experts);
                let (a, b) = (t.layers.start, t.layers.end);
                let room = self.spare_room();
                let right = (b < layers && self.layer_cost(b, &ex) <= room)
                    .then(|| self.layer_score(b, &ex));
                let left = (a > 0 && self.layer_cost(a - 1, &ex) <= room)
                    .then(|| self.layer_score(a - 1, &ex));
                match (right, left) {
                    (Some(r), Some(l)) if l < r => self.tramos[i].layers = a - 1..b,
                    (Some(_), _) => self.tramos[i].layers = a..b + 1,
                    (None, Some(_)) => self.tramos[i].layers = a - 1..b,
                    // A trunk node does not scatter helper duplicates with its slack.
                    (None, None) => return false,
                }
                self.refresh();
                true
            }
            None => {
                // The window of whole layers, as long as the budget allows, whose
                // pieces the network replicates least on average.
                let room = self.spare_room();
                let mut best: Option<(u32, u32, u64)> = None; // (start, len, score)
                for s in 0..layers {
                    let (mut k, mut spent, mut score) = (0u32, 0u64, 0u64);
                    while s + k < layers {
                        let c = self.layer_cost(s + k, &all);
                        if spent + c > room {
                            break;
                        }
                        spent += c;
                        score += self.layer_score(s + k, &all);
                        k += 1;
                    }
                    if k == 0 {
                        continue;
                    }
                    let better = match best {
                        None => true,
                        Some((_, bk, bs)) => {
                            let (l, r) = (
                                u128::from(score) * u128::from(bk),
                                u128::from(bs) * u128::from(k),
                            );
                            l < r || (l == r && k > bk)
                        }
                    };
                    if better {
                        best = Some((s, k, score));
                    }
                }
                let Some((s, k, _)) = best else {
                    return self.duplicate_experts();
                };
                self.tramos.insert(
                    0,
                    Tramo {
                        layers: s..s + k,
                        trunk: true,
                        experts: all,
                    },
                );
                self.refresh();
                true
            }
        }
    }

    /// Helper experts for the least replicated ones the node does not hold yet.
    fn duplicate_experts(&mut self) -> bool {
        let elig = self.eligibility(|_, _, _| true);
        let min = elig
            .iter()
            .enumerate()
            .flat_map(|(l, row)| {
                row.iter()
                    .enumerate()
                    .filter(|(_, ok)| **ok)
                    .map(move |(e, _)| PieceId::Expert {
                        layer: l as u32,
                        expert: e as u32,
                    })
            })
            .map(|p| self.cnt(&p))
            .min();
        let Some(min) = min else {
            return false;
        };
        let elig = self.eligibility(|s, _, p| s.cnt(p) == min);
        self.take_helper(&elig, self.spare_room())
    }
}

/// What a node sees of the network when it chooses, each its own thing.
#[derive(Clone, Copy)]
pub struct Seen<'a> {
    /// What the peers serve.
    pub coverage: &'a Coverage,
    /// What the others are taking.
    pub taking: &'a Coverage,
    /// What the peers that may be choosing now are taking, each with its id
    /// (they are not in `taking`).
    pub rivals: &'a [(PeerId, Holdings)],
}

impl<'a> Seen<'a> {
    pub fn new(
        coverage: &'a Coverage,
        taking: &'a Coverage,
        rivals: &'a [(PeerId, Holdings)],
    ) -> Self {
        Self {
            coverage,
            taking,
            rivals,
        }
    }
}

/// What this node should hold of `model`: it keeps what it has (shedding first what is
/// over `budget`: [`fit`]) and takes more by the rules at the top of this file.
///
/// Contract: what `seen` holds is built from the network EXCLUDING this node, and all of it
/// is for the same `model`. Shedding counts only the coverage: what is still being fetched
/// is no copy to rely on. Taking counts all three. `mine` is what
/// the node holds before this pick (another model counts as nothing); the tie-break only
/// acts on intent before anything is loaded.
pub fn choose(
    layout: &Layout,
    seen: &Seen,
    model: &str,
    mine: &Holdings,
    budget: Budget,
    me: PeerId,
) -> Holdings {
    let Seen {
        coverage,
        taking,
        rivals,
    } = *seen;
    let start = fit(layout, coverage, model, mine, budget);
    let mut cov = coverage.clone();
    cov.merge(taking);
    let me_bytes = me.to_bytes();
    for (peer, h) in rivals {
        if peer.to_bytes() < me_bytes {
            cov.add(layout, h);
        }
    }
    let mut sel = Sel::new(layout, cov, budget, start.tramos);
    while sel.uncovered_layers() || sel.missing_experts() || sel.duplicate() {}
    Holdings {
        model: model.to_string(),
        tramos: sel.tramos,
        taking: Vec::new(),
        layer_micros: 0,
        ..Default::default()
    }
}

/// Piece bytes of whole layers `layers` (trunk + every expert that exists).
pub fn layer_bytes(layout: &Layout, layers: Range<u32>) -> u64 {
    clamp(&layers, layout.layers)
        .map(|l| {
            let experts: u64 = experts_of(layout, l, 0..layout.experts)
                .map(|p| layout.piece_bytes(&p))
                .sum();
            layout.piece_bytes(&PieceId::Trunk(l)) + experts
        })
        .sum()
}

/// Piece bytes of the largest trunk piece: one layer of a model without experts, the
/// unit by which a node's memory moves (0 for a model without layers).
pub fn largest_trunk_bytes(layout: &Layout) -> u64 {
    largest_trunk_in(layout, 0..layout.layers)
}

/// Piece bytes of the experts of the largest layer: one of the two units by which
/// a node's memory on a GPU moves, next to a trunk piece (0 in a dense model).
pub fn largest_experts_bytes(layout: &Layout) -> u64 {
    (0..layout.layers)
        .map(|l| {
            experts_of(layout, l, 0..layout.experts)
                .map(|p| layout.piece_bytes(&p))
                .sum()
        })
        .max()
        .unwrap_or(0)
}

/// Piece bytes of the largest trunk piece of `layers` (0 for none).
fn largest_trunk_in(layout: &Layout, layers: Range<u32>) -> u64 {
    layers
        .map(|l| layout.piece_bytes(&PieceId::Trunk(l)))
        .max()
        .unwrap_or(0)
}

/// The RAM a disk tramo needs while it runs: largest trunk piece + largest expert
/// piece of `layers` (a disk layer is read one piece at a time, design 5.3).
pub fn disk_work_bytes(layout: &Layout, layers: Range<u32>) -> u64 {
    let layers = clamp(&layers, layout.layers);
    let trunk = largest_trunk_in(layout, layers.clone());
    let expert = layers
        .flat_map(|l| experts_of(layout, l, 0..layout.experts))
        .map(|p| layout.piece_bytes(&p))
        .max()
        .unwrap_or(0);
    trunk + expert
}

/// The layers `h`'s trunk tramos cover in RAM.
pub(crate) fn trunks(h: &Holdings) -> impl Iterator<Item = &Range<u32>> {
    h.tramos.iter().filter(|t| t.trunk).map(|t| &t.layers)
}

/// The disk tramos `h` runs or is taking (none for a node that says it cannot use disk).
pub(crate) fn disks(h: &Holdings) -> impl Iterator<Item = &Range<u32>> {
    h.disk.iter().chain(&h.disk_taking)
}

/// How many layers `a` and `b` share.
pub(crate) fn overlap(a: &Range<u32>, b: &Range<u32>) -> u32 {
    a.end.min(b.end).saturating_sub(a.start.max(b.start))
}

/// Whether `a` and `b` share a layer (or `a`, empty, lies inside `b`).
pub(crate) fn overlaps(a: &Range<u32>, b: &Range<u32>) -> bool {
    a.start < b.end && b.start < a.end
}

/// Whether `a` and `b` share a layer or touch: one call can run both.
pub(crate) fn touches(a: &Range<u32>, b: &Range<u32>) -> bool {
    a.start <= b.end && b.start <= a.end
}

/// Whether `a` and `b` neither share a layer nor touch: one call cannot run both
/// without the layers between.
pub(crate) fn apart(a: &Range<u32>, b: &Range<u32>) -> bool {
    !touches(a, b)
}

/// The layers from the first of `a` and `b` to the last.
pub(crate) fn span(a: &Range<u32>, b: &Range<u32>) -> Range<u32> {
    a.start.min(b.start)..a.end.max(b.end)
}

/// The order in which `mine`'s disk tramos get room, as a sort key (the most needed
/// first): those glued to its trunk before a detached one, the side it already holds
/// (runs or is taking) first, then after its trunk, then before.
pub(crate) fn disk_order(mine: &Holdings, tramo: &Range<u32>) -> (bool, bool, bool) {
    let held = disks(mine).any(|d| overlaps(d, tramo));
    let after = trunks(mine).next().is_some_and(|t| tramo.start >= t.end);
    (detached(mine, tramo), !held, !after)
}

/// Whether `tramo`, a disk tramo of `mine`, is detached from its trunk: it has one,
/// and the tramo neither touches nor overlaps it. A call goes through it apart.
pub(crate) fn detached(mine: &Holdings, tramo: &Range<u32>) -> bool {
    let mut trunks = trunks(mine).filter(|t| !t.is_empty()).peekable();
    trunks.peek().is_some() && trunks.all(|t| apart(tramo, t))
}

/// The layers of `disk` (disk tramos of `h`) that `h` runs in one call, as a mask of
/// the layers of `in_ram` (red estable 5.4, c): with a trunk, those glued to it,
/// directly or through its other disk layers, up to a layer someone holds in RAM
/// (`in_ram`, as the strict chain does); without one, all of them. And the rest of
/// `disk`, apart: the layers a call goes through on their own, as a detached tramo.
fn glued_and_apart<'a>(
    h: &Holdings,
    disk: impl Iterator<Item = &'a Range<u32>>,
    in_ram: &[bool],
) -> (Vec<bool>, Vec<bool>) {
    let n = in_ram.len() as u32;
    let mut on_disk = vec![false; n as usize];
    disk.flat_map(|d| clamp(d, n))
        .for_each(|l| on_disk[l as usize] = true);
    let trunks: Vec<Range<u32>> = (trunks(h).map(|t| clamp(t, n)))
        .filter(|t| !t.is_empty())
        .collect();
    if trunks.is_empty() {
        return (on_disk, vec![false; n as usize]);
    }
    let lent = |l: &u32| on_disk[*l as usize] && !in_ram[*l as usize];
    let mut reached = vec![false; n as usize];
    for t in trunks {
        let after = (t.end..n).take_while(lent);
        let before = (0..t.start).rev().take_while(lent);
        after.chain(before).for_each(|l| reached[l as usize] = true);
    }
    // What is left on disk is apart.
    on_disk.iter_mut().zip(&reached).for_each(|(d, r)| *d &= !r);
    (reached, on_disk)
}

/// What the network does with each layer, as [`disk_tramos`] weighs it.
struct Layers {
    /// This node may run the layer from disk: nobody holds it in RAM, and, unless it
    /// already serves it from disk, nobody else runs or is taking it on disk either
    /// (nor a lower rival). Only RAM takes what a node serves: settled holdings carry
    /// no PeerId, so two nodes serving the same layers on disk would both drop them,
    /// and take them again.
    gap: Vec<bool>,
    /// Only this node's disk would run the layer: nobody holds it in RAM, nor serves
    /// it on disk (settled, not only taking it).
    needs_me: Vec<bool>,
    /// This node may run the layer from a tramo detached from its trunk: only its disk
    /// would run it (`needs_me`), and, unless it already serves it from disk, nobody
    /// else runs or is taking it on disk, glued or detached (nor a lower rival).
    detached: Vec<bool>,
}

impl Layers {
    fn gap(&self, l: u32) -> bool {
        self.gap[l as usize]
    }

    fn needs_me(&self, l: u32) -> bool {
        self.needs_me[l as usize]
    }

    fn detached(&self, l: u32) -> bool {
        self.detached[l as usize]
    }
}

/// Each layer of `mine`'s model in the network (see [`Layers`]). Another node's disk
/// layers count only where it runs them in one call ([`in_one_call`]), across no layer
/// someone holds in RAM: those it cannot reach so are a gap however it announces them.
/// So a disk tramo cut off by someone's RAM bridges the network only until a node
/// glued to the cut-off part serves it.
///
/// `served` counts only settled disk tramos, a rival's too, never one being taken
/// (unlike the plan's "nor being taken by a lower rival", approved by the user): a
/// node starting a take of the cut-off part must not make the node serving it drop
/// it while it downloads.
fn missing_layers(
    layout: &Layout,
    mine: &Holdings,
    others: &[Holdings],
    me: PeerId,
    rivals: &[(PeerId, Holdings)],
) -> Layers {
    let n = layout.layers;
    let none = || vec![false; n as usize];
    let (mut in_ram, mut serves) = (none(), none());
    let cover = |mask: &mut Vec<bool>, r: &Range<u32>| {
        for l in clamp(r, n) {
            mask[l as usize] = true;
        }
    };
    let same = |h: &Holdings| h.model == mine.model;
    let others: Vec<&Holdings> = others.iter().filter(|h| same(h)).collect();
    let rivals: Vec<(bool, &Holdings)> = (rivals.iter().filter(|(_, h)| same(h)))
        .map(|(peer, h)| (peer.to_bytes() < me.to_bytes(), h))
        .collect();
    // First the RAM, which every disk reach stops at.
    let everyone = std::iter::once(mine)
        .chain(others.iter().copied())
        .chain(rivals.iter().map(|(_, h)| *h));
    everyone.for_each(|h| trunks(h).for_each(|r| cover(&mut in_ram, r)));
    mine.disk.iter().for_each(|r| cover(&mut serves, r));
    let or = |mask: &mut [bool], more: &[bool]| {
        mask.iter_mut().zip(more).for_each(|(m, more)| *m |= more);
    };
    // Glued (or without a trunk), and detached: a detached tramo bridges only until
    // someone runs its layers glued. What a node is taking counts for the others,
    // and for a lower rival.
    let (mut served, mut on_disk, mut apart) = (none(), none(), none());
    let peers = (others.iter().map(|h| (true, *h))).chain(rivals.iter().copied());
    for (counts_taking, h) in peers {
        let settled = glued_and_apart(h, h.disk.iter(), &in_ram);
        or(&mut served, &settled.0);
        or(&mut apart, &settled.1);
        if counts_taking {
            let all = match h.disk_taking.is_empty() {
                true => settled,
                false => glued_and_apart(h, disks(h), &in_ram),
            };
            or(&mut on_disk, &all.0);
            or(&mut apart, &all.1);
        }
    }
    let all = 0..n as usize;
    let needs_me: Vec<bool> = all.clone().map(|l| !in_ram[l] && !served[l]).collect();
    Layers {
        gap: (all.clone())
            .map(|l| !in_ram[l] && (serves[l] || !on_disk[l]))
            .collect(),
        detached: all
            .map(|l| needs_me[l] && (serves[l] || (!on_disk[l] && !apart[l])))
            .collect(),
        needs_me,
    }
}

/// How many of `layers`, in order, fit together in `room` piece bytes.
fn fitting(layout: &Layout, layers: impl Iterator<Item = u32>, room: u64) -> u32 {
    let mut spent = 0u64;
    let fit = layers.take_while(|&l| {
        spent += layer_bytes(layout, l..l + 1);
        spent <= room
    });
    fit.count() as u32
}

/// The disk tramos `mine` should run (design 5.1 and 5.3, red estable 5.4): layers
/// nobody holds in RAM nor on disk, whole layers whose piece bytes (trunk + every
/// expert) fit in `disk_room` between them. With a trunk, at most one right after its
/// end and one right before its start, sharing the room: the side it already holds
/// (runs or is taking) first, then after the trunk, then before. Without a trunk, one
/// anywhere: where it already is (it does not move to a bigger gap while part of its
/// place is still missing), else the gap with most layers, else the lowest. Drops what
/// someone now holds in RAM, but for the glue point (red estable 5.4, a): a served
/// tramo beside the trunk that someone else's RAM cuts off from it stays whole, up to
/// its last layer nobody else holds in RAM nor serves on disk, so one call still goes
/// through trunk and disk. Short of room, such a tramo keeps the layers nearest the
/// trunk, those in someone else's RAM too (a limit: the bridge is transient). Sorted;
/// empty when nothing is missing or nothing fits.
///
/// Contract, as in [`choose`]: `others` is the network EXCLUDING this node and its
/// `rivals`, and only holdings of `mine`'s model count. A layer is held in RAM when
/// some trunk tramo covers it (helper experts never do: only whole layers go to disk).
/// A rival's disk tramo counts when its `PeerId` is lower than `me` (the higher
/// yields); its trunk tramos in RAM always count, since the RAM rules never yield to
/// disk. Another node's disk layers count only where it runs them in one call (red
/// estable 5.4, c): glued to its trunk, directly or through its other disk layers but
/// across no layer someone holds in RAM, or all of them if it has no trunk.
/// The layers `mine` already serves on disk (`mine.disk`) yield to RAM (design 5.3,
/// "Soltar") and, only once cut off from its trunk by RAM, to another node serving
/// them on disk. Glued to its trunk, another node serving them on disk too, or a
/// lower rival taking them on disk, leaves them where they are (a harmless duplicate;
/// settled holdings carry no `PeerId`, so both would drop them and take them again
/// forever). What `mine` is only taking (`mine.disk_taking`) yields to both, like a
/// new pick.
///
/// A node with a trunk also takes one tramo detached from it (and from the tramos
/// glued to it), with the room they leave, where a gap no node glued to it runs: a
/// node glued to a gap may lack the memory to run disk layers, and the network
/// would not answer. A call goes through it apart (the chain visits the node
/// twice). It counts for no one else's glued pick: it goes as soon as someone serves
/// its layers glued (or without a trunk) or takes them in RAM. Two nodes about to
/// take it detached settle it as above, the higher `PeerId` yielding.
/// The RAM rules (1–3) do not look at disk tramos. A node that announces it cannot
/// run disk layers takes none, and the disk of such a peer covers no layer (its RAM
/// still does).
pub fn disk_tramos(
    layout: &Layout,
    mine: &Holdings,
    others: &[Holdings],
    me: PeerId,
    rivals: &[(PeerId, Holdings)],
    disk_room: u64,
) -> Vec<Range<u32>> {
    if mine.cannot_run_disk() {
        return Vec::new();
    }
    let n = layout.layers;
    let layers = missing_layers(layout, mine, others, me, rivals);
    let Some(trunk) = trunks(mine).map(|t| clamp(t, n)).find(|t| !t.is_empty()) else {
        let tramo = one_tramo(layout, mine, |l| layers.gap(l), None, disk_room);
        return tramo.into_iter().collect();
    };
    let (mut tramos, room) = beside_trunk(layout, mine, &layers, trunk.clone(), disk_room);
    // One detached tramo, with the room the glued ones leave, apart from them all.
    let glued = tramos.iter().fold(trunk, |all, t| span(&all, t));
    let apart = one_tramo(layout, mine, |l| layers.detached(l), Some(&glued), room);
    tramos.extend(apart);
    tramos.sort_by_key(|tramo| tramo.start);
    tramos
}

/// [`disk_tramos`] for a node with trunk `t`: at most one tramo right after it and
/// one right before it, sharing `disk_room` in [`disk_order`].
fn beside_trunk(
    layout: &Layout,
    mine: &Holdings,
    layers: &Layers,
    t: Range<u32>,
    disk_room: u64,
) -> (Vec<Range<u32>>, u64) {
    let n = layout.layers;
    let gap = |l: u32| layers.gap(l);
    let end = (t.end..n).find(|&l| !gap(l)).unwrap_or(n);
    let start = (0..t.start).rev().find(|&l| !gap(l)).map_or(0, |l| l + 1);
    // The glue point: a served tramo on either side, cut off from the trunk by
    // someone else's RAM, goes on to its last layer only this node would run.
    let served = || mine.disk.iter().map(|d| clamp(d, n));
    let end = (served().filter(|d| d.start <= end && end < d.end))
        .filter_map(|d| (end..d.end).rev().find(|&l| layers.needs_me(l)))
        .fold(end, |end, last| end.max(last + 1));
    let start = (served().filter(|d| d.start < start && start <= d.end))
        .filter_map(|d| (d.start..start).find(|&l| layers.needs_me(l)))
        .fold(start, u32::min);
    // (the missing run on that side, whether it is after the trunk), in the order
    // they get the room.
    let mut sides = [(t.end..end, true), (start..t.start, false)];
    sides.sort_by_key(|(run, _)| disk_order(mine, run));
    let mut room = disk_room;
    let mut tramos: Vec<Range<u32>> = Vec::new();
    for (run, after) in sides {
        let tramo = if after {
            run.start..run.start + fitting(layout, run.clone(), room)
        } else {
            run.end - fitting(layout, run.clone().rev(), room)..run.end
        };
        room -= layer_bytes(layout, tramo.clone());
        if !tramo.is_empty() {
            tramos.push(tramo);
        }
    }
    tramos.sort_by_key(|tramo| tramo.start);
    (tramos, room)
}

/// One disk tramo in the runs of layers `free` says it may take (for a node without a
/// trunk, or detached from the trunk and the tramos glued to it, `glued`, without
/// touching them): where it already is, else in the run with most layers, else the
/// lowest. What fits in `disk_room` of it.
fn one_tramo(
    layout: &Layout,
    mine: &Holdings,
    gap: impl Fn(u32) -> bool,
    glued: Option<&Range<u32>>,
    disk_room: u64,
) -> Option<Range<u32>> {
    let n = layout.layers;
    let held: Vec<Range<u32>> = disks(mine).map(|d| clamp(d, n)).collect();
    let keeps = |run: &Range<u32>| held.iter().any(|d| overlaps(d, run));
    // Each place the tramo may go: (the run of missing layers there, what fits of it).
    let mut places = Vec::new();
    for run in runs((0..n).filter(|&l| gap(l))) {
        if glued.is_some_and(|g| !apart(&run, g)) {
            continue;
        }
        // Where it already is, it stays: what it holds, then on up the run, then down.
        let kept = (held.iter())
            .filter(|d| overlaps(d, &run))
            .map(|d| d.start.max(run.start)..d.end.min(run.end))
            .reduce(|a, b| span(&a, &b));
        let tramo = match kept {
            Some(kept) => around(layout, kept, &run, disk_room),
            None => run.start..run.start + fitting(layout, run.clone(), disk_room),
        };
        places.push((run, tramo));
    }
    // Where it already is first, then the most layers, then the lowest.
    places
        .into_iter()
        .filter(|(_, r)| !r.is_empty())
        .min_by_key(|(run, r)| (!keeps(run), Reverse(r.len())))
        .map(|(_, r)| r)
}

/// The layers of `run` a tramo that holds `kept` of it takes with `disk_room`: from
/// the start of `kept` up as far as it fits, then down from it with what is left.
fn around(layout: &Layout, kept: Range<u32>, run: &Range<u32>, disk_room: u64) -> Range<u32> {
    let end = kept.start + fitting(layout, kept.start..run.end, disk_room);
    let left = disk_room.saturating_sub(layer_bytes(layout, kept.start..end));
    let start = kept.start - fitting(layout, (run.start..kept.start).rev(), left);
    start..end
}

#[derive(Clone, Copy)]
enum Trim {
    LayerEnd,
    LayerStart,
    ExpertEnd,
    ExpertStart,
}

impl Trim {
    const ALL: [Trim; 4] = [
        Trim::LayerEnd,
        Trim::LayerStart,
        Trim::ExpertEnd,
        Trim::ExpertStart,
    ];

    fn is_layer(self) -> bool {
        matches!(self, Trim::LayerEnd | Trim::LayerStart)
    }

    /// The pieces of `layout` this trim takes off a tramo.
    fn removed(self, layout: &Layout, t: &Tramo) -> Vec<PieceId> {
        match self {
            Trim::LayerEnd | Trim::LayerStart => {
                let layer = if matches!(self, Trim::LayerEnd) {
                    t.layers.end - 1
                } else {
                    t.layers.start
                };
                let mut v = Vec::new();
                if t.trunk {
                    v.push(PieceId::Trunk(layer));
                }
                v.extend(experts_of(layout, layer, t.experts.clone()));
                v
            }
            Trim::ExpertEnd | Trim::ExpertStart => {
                if t.experts.is_empty() {
                    return Vec::new();
                }
                let expert = if matches!(self, Trim::ExpertEnd) {
                    t.experts.end - 1
                } else {
                    t.experts.start
                };
                t.layers
                    .clone()
                    .map(|layer| PieceId::Expert { layer, expert })
                    .filter(|p| exists(layout, p))
                    .collect()
            }
        }
    }

    fn apply(self, t: &mut Tramo) {
        match self {
            Trim::LayerEnd => t.layers.end -= 1,
            Trim::LayerStart => t.layers.start += 1,
            Trim::ExpertEnd => t.experts.end -= 1,
            Trim::ExpertStart => t.experts.start += 1,
        }
    }
}

/// What remains of `mine` within `budget`: shed down to `budget.cover`, then duplicates
/// given back down to `budget.spare` (`shed`, then `shed_spares`).
pub fn fit(
    layout: &Layout,
    coverage: &Coverage,
    model: &str,
    mine: &Holdings,
    budget: Budget,
) -> Holdings {
    let kept = shed(layout, coverage, model, mine, budget.cover);
    shed_spares(layout, coverage, model, &kept, budget.spare)
}

/// What remains of `mine` within `budget`. Trims one end of one tramo at a time, so what
/// is left is always representable: the most replicated pieces go first, then helper
/// pieces, then the trunks at the ends of the trunk tramo.
pub fn shed(
    layout: &Layout,
    coverage: &Coverage,
    model: &str,
    mine: &Holdings,
    budget: u64,
) -> Holdings {
    trim_to(layout, coverage, model, mine, budget, false)
}

/// What remains of `mine` once it gives back duplicates (ends of tramos whose every
/// piece another node holds, the most replicated first) until it fits in `budget`:
/// the kinds rule 3 adds, whole layers of a trunk tramo and helper experts. Never the
/// only copy of a piece, so what is left may stay over `budget`.
pub fn shed_spares(
    layout: &Layout,
    coverage: &Coverage,
    model: &str,
    mine: &Holdings,
    budget: u64,
) -> Holdings {
    trim_to(layout, coverage, model, mine, budget, true)
}

/// `shed`, or with `spares_only` `shed_spares`.
fn trim_to(
    layout: &Layout,
    coverage: &Coverage,
    model: &str,
    mine: &Holdings,
    budget: u64,
    spares_only: bool,
) -> Holdings {
    // Holdings of another model are nothing to this one.
    let own = if mine.model == model {
        mine.tramos.clone()
    } else {
        Vec::new()
    };
    let mut tramos = normalize(layout, own);
    while !tramos.is_empty() && cost(layout, &pieces_of(layout, &tramos)) > budget {
        // (class, summed coverage, piece count, tramo, trim); lower class first, then
        // the higher average coverage.
        let mut best: Option<(u8, u64, u64, usize, Trim)> = None;
        for (i, t) in tramos.iter().enumerate() {
            for trim in Trim::ALL {
                let removed = trim.removed(layout, t);
                if removed.is_empty() {
                    continue;
                }
                let counts: Vec<u32> = removed.iter().map(|p| coverage.count(p)).collect();
                let min = counts.iter().copied().min().unwrap_or(0);
                let sum: u64 = counts.iter().map(|&c| u64::from(c)).sum();
                let n = removed.len() as u64;
                let class = if min >= 1 {
                    0
                } else if !t.trunk {
                    1
                } else if trim.is_layer() {
                    2
                } else {
                    3
                };
                // Spares are what rule 3 adds: whole layers to a trunk tramo, or helper
                // experts. A trunk tramo's expert column is never one, even when helpers
                // hold it: the layers may have no other trunk.
                if spares_only && (class > 0 || (t.trunk && !trim.is_layer())) {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((bc, bs, bn, _, _)) => {
                        class < bc
                            || (class == bc
                                && u128::from(sum) * u128::from(bn)
                                    > u128::from(bs) * u128::from(n))
                    }
                };
                if better {
                    best = Some((class, sum, n, i, trim));
                }
            }
        }
        let Some((_, _, _, i, trim)) = best else {
            break;
        };
        trim.apply(&mut tramos[i]);
        tramos = normalize(layout, tramos);
    }
    Holdings {
        model: model.to_string(),
        tramos,
        taking: Vec::new(),
        layer_micros: 0,
        ..Default::default()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use candle_core::quantized::GgmlDType;
    use iamule_model::layout::{ByteRange, TensorSlice};
    use std::collections::{BTreeMap, BTreeSet, HashMap};

    const TRUNK: u64 = 10;
    const EXPERT: u64 = 3;

    fn slice(len: u64) -> Vec<TensorSlice> {
        vec![TensorSlice {
            name: "t".into(),
            dtype: GgmlDType::F32,
            dims: vec![1],
            range: ByteRange {
                file: 0,
                offset: 0,
                len,
            },
        }]
    }

    /// A layout of `layers` layers of `experts` experts, its pieces of made-up sizes.
    pub(crate) fn layout(layers: u32, experts: u32) -> Layout {
        let mut pieces = BTreeMap::new();
        pieces.insert(PieceId::Ends, slice(1000));
        for l in 0..layers {
            pieces.insert(PieceId::Trunk(l), slice(TRUNK));
            for e in 0..experts {
                pieces.insert(
                    PieceId::Expert {
                        layer: l,
                        expert: e,
                    },
                    slice(EXPERT),
                );
            }
        }
        Layout {
            files: vec![0],
            layers,
            experts,
            pieces,
            metadata: HashMap::new(),
        }
    }

    fn holdings(tramos: Vec<Tramo>) -> Holdings {
        Holdings {
            model: "m".into(),
            tramos,
            taking: Vec::new(),
            layer_micros: 0,
            ..Default::default()
        }
    }

    fn trunk(layers: std::ops::Range<u32>, experts: std::ops::Range<u32>) -> Tramo {
        Tramo {
            layers,
            trunk: true,
            experts,
        }
    }

    fn helper(layers: std::ops::Range<u32>, experts: std::ops::Range<u32>) -> Tramo {
        Tramo {
            layers,
            trunk: false,
            experts,
        }
    }

    fn pieces_of(layout: &Layout, h: &Holdings) -> BTreeSet<PieceId> {
        let mut set = BTreeSet::new();
        for t in &h.tramos {
            for l in t.layers.clone() {
                assert!(l < layout.layers, "layer out of range");
                if t.trunk {
                    set.insert(PieceId::Trunk(l));
                }
                for e in t.experts.clone() {
                    assert!(e < layout.experts, "expert out of range");
                    set.insert(PieceId::Expert {
                        layer: l,
                        expert: e,
                    });
                }
            }
        }
        set
    }

    fn bytes(layout: &Layout, h: &Holdings) -> u64 {
        pieces_of(layout, h)
            .iter()
            .map(|p| layout.piece_bytes(p))
            .sum()
    }

    fn one_layer_bytes(experts: u32) -> u64 {
        TRUNK + EXPERT * experts as u64
    }

    fn cov(layout: &Layout, others: &[Holdings]) -> Coverage {
        Coverage::from_network(layout, "m", others.iter())
    }

    /// Two distinct peers, `.0 < .1` by their bytes.
    fn two_peers() -> (PeerId, PeerId) {
        let mk = |b: u8| {
            let mut v = vec![0x12, 0x20];
            v.extend([b; 32]);
            PeerId::from_bytes(&v).unwrap()
        };
        (mk(1), mk(2))
    }

    fn trunk_layers(h: &Holdings) -> Vec<u32> {
        h.tramos
            .iter()
            .filter(|t| t.trunk)
            .flat_map(|t| t.layers.clone())
            .collect()
    }

    #[test]
    fn covers_before_duplicating() {
        let lay = layout(24, 8);
        let other = holdings(vec![trunk(0..12, 0..8)]);
        let c = cov(&lay, &[other]);
        let (me, _) = two_peers();
        let r = choose(
            &lay,
            &Seen::new(&c, &cov(&lay, &[]), &[]),
            "m",
            &holdings(vec![]),
            Budget::flat(12 * one_layer_bytes(8)),
            me,
        );
        assert_eq!(r.tramos, vec![trunk(12..24, 0..8)]);
    }

    #[test]
    fn a_taken_layer_is_not_chosen_again() {
        let lay = layout(24, 8);
        let (me, _) = two_peers();
        let taking = cov(&lay, &[holdings(vec![trunk(0..12, 0..8)])]);
        let r = choose(
            &lay,
            &Seen::new(&cov(&lay, &[]), &taking, &[]),
            "m",
            &holdings(vec![]),
            Budget::flat(12 * one_layer_bytes(8)),
            me,
        );
        assert_eq!(r.tramos, vec![trunk(12..24, 0..8)]);
    }

    #[test]
    fn prefers_whole_contiguous_layers() {
        let lay = layout(24, 8);
        let (me, _) = two_peers();
        let budget = 12 * one_layer_bytes(8) + 5; // slack below a 13th layer
        let first = choose(
            &lay,
            &Seen::new(&cov(&lay, &[]), &cov(&lay, &[]), &[]),
            "m",
            &holdings(vec![]),
            Budget::flat(budget),
            me,
        );
        assert_eq!(first.tramos, vec![trunk(0..12, 0..8)]);
        let second = choose(
            &lay,
            &Seen::new(&cov(&lay, &[first]), &cov(&lay, &[]), &[]),
            "m",
            &holdings(vec![]),
            Budget::flat(budget),
            me,
        );
        assert_eq!(second.tramos, vec![trunk(12..24, 0..8)]);
    }

    #[test]
    fn becomes_a_helper_when_no_layer_fits() {
        let lay = layout(24, 8);
        let other = holdings(vec![trunk(0..24, 0..4)]);
        let c = cov(&lay, &[other]);
        let (me, _) = two_peers();
        let budget = one_layer_bytes(8) - 1; // not even one layer
        let r = choose(
            &lay,
            &Seen::new(&c, &cov(&lay, &[]), &[]),
            "m",
            &holdings(vec![]),
            Budget::flat(budget),
            me,
        );
        assert!(trunk_layers(&r).is_empty());
        assert!(!r.tramos.is_empty());
        assert!(bytes(&lay, &r) <= budget);
        for t in &r.tramos {
            assert!(!t.trunk);
            assert!(t.experts.start >= 4 && t.experts.end <= 8, "{t:?}");
            assert!(!t.experts.is_empty());
        }
    }

    /// GLM's first layer is dense: a helper takes no experts of it, which do
    /// not exist.
    #[test]
    fn a_helper_skips_the_layers_without_experts() {
        let lay = glm_layout(24, 8);
        let other = holdings(vec![trunk(0..24, 0..4)]);
        let c = cov(&lay, &[other]);
        let (me, _) = two_peers();
        let budget = one_layer_bytes(8) - 1; // not even one layer
        let r = choose(
            &lay,
            &Seen::new(&c, &cov(&lay, &[]), &[]),
            "m",
            &holdings(vec![]),
            Budget::flat(budget),
            me,
        );
        assert!(!r.tramos.is_empty());
        for t in &r.tramos {
            assert!(!t.trunk && t.layers.start >= 1, "{t:?}");
        }
        assert!((1..=budget).contains(&bytes(&lay, &r)));
    }

    /// A layout like GLM's: layer 0 is dense, with no expert pieces.
    fn glm_layout(layers: u32, experts: u32) -> Layout {
        let mut lay = layout(layers, experts);
        lay.pieces
            .retain(|p, _| !matches!(p, PieceId::Expert { layer: 0, .. }));
        lay
    }

    /// A trunk tramo over the dense layer holds its trunk, never experts it
    /// does not have: a node would try to fetch them forever.
    #[test]
    fn a_trunk_over_a_dense_layer_holds_no_experts_of_it() {
        let lay = glm_layout(4, 8);
        let h = holdings(vec![trunk(0..4, 0..8)]);
        let got = pieces(&lay, &h);
        assert!(got.iter().all(|p| lay.pieces.contains_key(p)), "{got:?}");
        assert!(got.contains(&PieceId::Trunk(0)));
        assert_eq!(got.len(), 4 + 3 * 8);
        // What a node with room for everything picks holds only real pieces.
        let (me, _) = two_peers();
        let r = choose(
            &lay,
            &Seen::new(&cov(&lay, &[]), &cov(&lay, &[]), &[]),
            "m",
            &holdings(vec![]),
            Budget::flat(u64::MAX),
            me,
        );
        assert_eq!(pieces(&lay, &r), got);
    }

    /// The dense layer, held by someone else too, is a duplicate the node can
    /// give back: its missing experts do not count as only copies.
    #[test]
    fn a_duplicated_dense_layer_is_a_spare() {
        let lay = glm_layout(4, 2);
        let c = cov(&lay, &[holdings(vec![trunk(0..1, 0..2)])]);
        let mine = holdings(vec![trunk(0..2, 0..2)]);
        let kept = shed_spares(&lay, &c, "m", &mine, one_layer_bytes(2));
        assert_eq!(kept.tramos, vec![trunk(1..2, 0..2)]);
    }

    #[test]
    fn simultaneous_rivals_do_not_pick_the_same_pieces() {
        let lay = layout(24, 8);
        let (low, high) = two_peers();
        let budget = 12 * one_layer_bytes(8);
        let c = cov(&lay, &[]);
        let alone = choose(
            &lay,
            &Seen::new(&c, &cov(&lay, &[]), &[]),
            "m",
            &holdings(vec![]),
            Budget::flat(budget),
            low,
        );
        // Each saw the other announce what it would take on its own.
        let a = choose(
            &lay,
            &Seen::new(&c, &cov(&lay, &[]), &[(high, alone.clone())]),
            "m",
            &holdings(vec![]),
            Budget::flat(budget),
            low,
        );
        let b = choose(
            &lay,
            &Seen::new(&c, &cov(&lay, &[]), &[(low, alone.clone())]),
            "m",
            &holdings(vec![]),
            Budget::flat(budget),
            high,
        );
        assert_eq!(a, alone, "the lower PeerId keeps its pick");
        let pa = pieces_of(&lay, &a);
        let pb = pieces_of(&lay, &b);
        assert!(!pb.is_empty());
        assert!(pa.is_disjoint(&pb), "rivals picked the same pieces");
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    fn random_holdings(rng: &mut Rng, lay: &Layout) -> Holdings {
        let mut tramos = Vec::new();
        let n = rng.below(3);
        for i in 0..n {
            let a = rng.below(lay.layers as u64) as u32;
            let b = a + 1 + rng.below((lay.layers - a) as u64) as u32;
            let x = rng.below(lay.experts as u64) as u32;
            let y = x + 1 + rng.below((lay.experts - x) as u64) as u32;
            tramos.push(Tramo {
                layers: a..b,
                trunk: i == 0 && rng.below(2) == 0,
                experts: x..y,
            });
        }
        holdings(tramos)
    }

    #[test]
    fn never_exceeds_the_budget() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let lay = layout(16, 6);
        let (me, other) = two_peers();
        let total = 16 * one_layer_bytes(6);
        for _ in 0..200 {
            let others: Vec<Holdings> = (0..rng.below(4))
                .map(|_| random_holdings(&mut rng, &lay))
                .collect();
            let rival = random_holdings(&mut rng, &lay);
            // At most one trunk tramo (the generator only makes the first one a trunk).
            let mine = random_holdings(&mut rng, &lay);
            let budget = rng.below(total + 50);
            let c = cov(&lay, &others);
            let r = choose(
                &lay,
                &Seen::new(&c, &cov(&lay, &[]), &[(other, rival)]),
                "m",
                &mine,
                Budget::flat(budget),
                me,
            );
            assert!(bytes(&lay, &r) <= budget, "over budget: {r:?} vs {budget}");
            assert!(!pieces_of(&lay, &r).contains(&PieceId::Ends));
            assert!(r.tramos.iter().filter(|t| t.trunk).count() <= 1);
            let s = shed(&lay, &c, "m", &mine, budget);
            assert!(bytes(&lay, &s) <= budget, "shed over budget");
            // Representable: ranges inside the layout, one trunk tramo at most.
            for t in &r.tramos {
                assert!(t.layers.start < t.layers.end && t.layers.end <= lay.layers);
                assert!(t.experts.start <= t.experts.end && t.experts.end <= lay.experts);
            }
            // It keeps what survives shedding, and all of `mine` when that fits.
            let kept = pieces_of(&lay, &r);
            assert!(
                pieces_of(&lay, &s).is_subset(&kept),
                "dropped what shed keeps"
            );
            if bytes(&lay, &mine) <= budget {
                assert!(pieces_of(&lay, &mine).is_subset(&kept), "dropped what fits");
            }
        }
    }

    #[test]
    fn shed_drops_replicated_first_and_keeps_the_tramo_contiguous() {
        let lay = layout(24, 8);
        let mine = holdings(vec![trunk(0..12, 0..8)]);
        // Layers 0..4 are also served by someone else.
        let c = cov(&lay, &[holdings(vec![trunk(0..4, 0..8)])]);
        let r = shed(&lay, &c, "m", &mine, 8 * one_layer_bytes(8));
        assert_eq!(r.tramos, vec![trunk(4..12, 0..8)]);
        // Nothing replicated: the trunk ends go, the tramo stays one contiguous range.
        let r = shed(&lay, &cov(&lay, &[]), "m", &mine, 5 * one_layer_bytes(8));
        assert_eq!(r.tramos.len(), 1);
        let t = &r.tramos[0];
        assert!(t.trunk && t.experts == (0..8));
        assert_eq!(t.layers.end - t.layers.start, 5);
        assert!(t.layers.end <= 12);
        // Helper pieces go before the trunk.
        let mine = holdings(vec![trunk(0..2, 0..8), helper(10..12, 0..4)]);
        let r = shed(&lay, &cov(&lay, &[]), "m", &mine, 2 * one_layer_bytes(8));
        assert_eq!(r.tramos, vec![trunk(0..2, 0..8)]);
    }

    #[test]
    fn shed_drops_even_the_only_copy() {
        let lay = layout(24, 8);
        let mine = holdings(vec![trunk(0..12, 0..8)]);
        let r = shed(
            &lay,
            &cov(&lay, &[]),
            "m",
            &mine,
            3 * one_layer_bytes(8) + 1,
        );
        assert!(bytes(&lay, &r) <= 3 * one_layer_bytes(8) + 1);
        assert_eq!(trunk_layers(&r).len(), 3);
        let r = shed(&lay, &cov(&lay, &[]), "m", &mine, 0);
        assert!(r.tramos.is_empty());
    }

    #[test]
    fn takes_the_gap_that_covers_most_before_duplicating() {
        let lay = layout(48, 4);
        let (me, _) = two_peers();
        let c = cov(&lay, &[holdings(vec![trunk(5..30, 0..4)])]);
        let r = choose(
            &lay,
            &Seen::new(&c, &cov(&lay, &[]), &[]),
            "m",
            &holdings(vec![]),
            Budget::flat(20 * one_layer_bytes(4)),
            me,
        );
        // 30..48 (18 layers) beats 0..5; the 0..5 gap is left, nothing is duplicated.
        assert_eq!(r.tramos, vec![trunk(30..48, 0..4)]);
    }

    #[test]
    fn dense_model_has_only_trunk_tramos() {
        let lay = layout(12, 0);
        let (me, _) = two_peers();
        let c = cov(&lay, &[holdings(vec![trunk(0..4, 0..0)])]);
        let r = choose(
            &lay,
            &Seen::new(&c, &cov(&lay, &[]), &[]),
            "m",
            &holdings(vec![]),
            Budget::flat(5 * TRUNK + 3),
            me,
        );
        assert_eq!(r.tramos, vec![trunk(4..9, 0..0)]);
        let s = shed(&lay, &cov(&lay, &[]), "m", &r, 2 * TRUNK);
        assert_eq!(trunk_layers(&s).len(), 2);
    }

    #[test]
    fn other_models_are_ignored_and_the_result_is_labelled() {
        let lay = layout(24, 8);
        let (me, _) = two_peers();
        let mut foreign = holdings(vec![trunk(0..24, 0..8)]);
        foreign.model = "other".into();
        let c = cov(&lay, &[foreign.clone()]);
        let r = choose(
            &lay,
            &Seen::new(&c, &cov(&lay, &[]), &[]),
            "m",
            &foreign,
            Budget::flat(12 * one_layer_bytes(8)),
            me,
        );
        assert_eq!(r.model, "m");
        assert_eq!(r.tramos, vec![trunk(0..12, 0..8)]);
        let s = shed(&lay, &c, "m", &foreign, 12 * one_layer_bytes(8));
        assert_eq!(s.model, "m");
        assert!(s.tramos.is_empty());
    }

    /// Rules 1 and 2 may spend the whole budget, duplicates only its spare part; and
    /// giving back spares drops duplicates alone, never the only copy of a piece.
    #[test]
    fn duplicates_stay_within_the_spare_budget() {
        let lay = layout(8, 2);
        let (me, _) = two_peers();
        let l = one_layer_bytes(2);
        let budget = Budget {
            cover: 6 * l,
            spare: 2 * l,
        };
        // Half the model is missing: the node takes it all, past the spare budget,
        // and gives none of it back.
        let c = cov(&lay, &[holdings(vec![trunk(0..4, 0..2)])]);
        let r = choose(
            &lay,
            &Seen::new(&c, &cov(&lay, &[]), &[]),
            "m",
            &holdings(vec![]),
            budget,
            me,
        );
        assert_eq!(r.tramos, vec![trunk(4..8, 0..2)]);
        assert_eq!(shed_spares(&lay, &c, "m", &r, 2 * l), r);
        // Everything is covered: duplicates up to the spare budget only.
        let c = cov(&lay, &[holdings(vec![trunk(0..8, 0..2)])]);
        let r = choose(
            &lay,
            &Seen::new(&c, &cov(&lay, &[]), &[]),
            "m",
            &holdings(vec![]),
            budget,
            me,
        );
        assert_eq!(bytes(&lay, &r), 2 * l);
        // Holding more duplicates than that, it gives back down to it.
        let mine = holdings(vec![trunk(0..5, 0..2)]);
        assert_eq!(
            bytes(&lay, &shed_spares(&lay, &c, "m", &mine, 2 * l)),
            2 * l
        );
        // The only copies of layers 3 and 4 stay, whatever the budget.
        let c = cov(&lay, &[holdings(vec![trunk(0..3, 0..2)])]);
        let kept = shed_spares(&lay, &c, "m", &mine, 0);
        assert_eq!(kept.tramos, vec![trunk(3..5, 0..2)]);
    }

    /// The office network of 2026-11-19: others hold 0..1 and 1..14 in RAM, this
    /// node the trunk 14..25, of 47 layers.
    fn office() -> (Layout, Vec<Holdings>, Holdings) {
        let lay = layout(47, 4);
        let others = vec![
            holdings(vec![trunk(0..1, 0..4)]),
            holdings(vec![trunk(1..14, 0..4)]),
        ];
        (lay, others, holdings(vec![trunk(14..25, 0..4)]))
    }

    fn on_disk(mut h: Holdings, layers: Range<u32>) -> Holdings {
        h.disk = vec![layers];
        h
    }

    fn without_disk(mut h: Holdings) -> Holdings {
        h.mark_no_disk();
        h
    }

    #[test]
    fn a_node_that_cannot_run_disk_takes_no_tramo() {
        let (lay, others, mine) = office();
        let (me, _) = two_peers();
        assert_eq!(
            disk_tramos(&lay, &mine, &others, me, &[], u64::MAX),
            vec![25..47]
        );
        assert_eq!(
            disk_tramos(&lay, &without_disk(mine), &others, me, &[], u64::MAX),
            vec![]
        );
    }

    #[test]
    fn an_incapable_peer_does_not_cover_a_gap_but_its_ram_does() {
        let (lay, mut others, mine) = office();
        let (me, _) = two_peers();
        others.push(on_disk(holdings(vec![]), 25..47));
        assert_eq!(disk_tramos(&lay, &mine, &others, me, &[], u64::MAX), vec![]);
        let peer = others.pop().unwrap();
        others.push(without_disk(peer));
        assert_eq!(
            disk_tramos(&lay, &mine, &others, me, &[], u64::MAX),
            vec![25..47]
        );
        // Its RAM, on the other hand, still leaves no hole to fill.
        others.pop();
        others.push(without_disk(holdings(vec![trunk(25..47, 0..4)])));
        assert_eq!(disk_tramos(&lay, &mine, &others, me, &[], u64::MAX), vec![]);
    }

    #[test]
    fn a_node_takes_the_missing_layers_after_its_trunk() {
        let (lay, others, mine) = office();
        let (me, _) = two_peers();
        let got = disk_tramos(&lay, &mine, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![25..47]);
    }

    #[test]
    fn the_disk_tramo_stops_where_the_disk_does() {
        let (lay, others, mine) = office();
        let (me, _) = two_peers();
        let room = 6 * one_layer_bytes(4) - 1; // five whole layers, not six
        let got = disk_tramos(&lay, &mine, &others, me, &[], room);
        assert_eq!(got, vec![25..30]);
        // Not even one layer fits.
        let got = disk_tramos(&lay, &mine, &others, me, &[], one_layer_bytes(4) - 1);
        assert_eq!(got, vec![]);
    }

    #[test]
    fn a_gap_before_the_trunk_is_taken_before_it() {
        let lay = layout(47, 4);
        let (me, _) = two_peers();
        let others = vec![holdings(vec![trunk(20..47, 0..4)])];
        let mine = holdings(vec![trunk(10..20, 0..4)]);
        let got = disk_tramos(&lay, &mine, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![0..10]);
        // Short of disk, the layers right before the trunk.
        let got = disk_tramos(&lay, &mine, &others, me, &[], 3 * one_layer_bytes(4));
        assert_eq!(got, vec![7..10]);
    }

    #[test]
    fn a_node_whose_trunk_touches_no_gap_takes_it_only_detached() {
        let lay = layout(47, 4);
        let (me, _) = two_peers();
        let others = vec![
            holdings(vec![trunk(0..1, 0..4)]),
            holdings(vec![trunk(14..25, 0..4)]),
        ];
        let mine = holdings(vec![trunk(1..14, 0..4)]);
        assert_eq!(
            disk_tramos(&lay, &mine, &others, me, &[], u64::MAX),
            vec![25..47]
        );
        // Nothing missing: nothing.
        let mut others = others;
        others.push(holdings(vec![trunk(25..47, 0..4)]));
        assert_eq!(disk_tramos(&lay, &mine, &others, me, &[], u64::MAX), vec![]);
    }

    #[test]
    fn a_node_without_a_trunk_takes_a_gap_anywhere() {
        let lay = layout(47, 4);
        let (me, _) = two_peers();
        // Its helper experts do not make it a trunk node.
        let mine = holdings(vec![helper(0..25, 0..2)]);
        let others = vec![holdings(vec![trunk(0..25, 0..4)])];
        let got = disk_tramos(&lay, &mine, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![25..47]);
        // A gap in the middle; with two gaps, the one with most layers.
        let others = vec![
            holdings(vec![trunk(0..10, 0..4)]),
            holdings(vec![trunk(20..44, 0..4)]),
        ];
        let got = disk_tramos(&lay, &holdings(vec![]), &others, me, &[], u64::MAX);
        assert_eq!(got, vec![10..20]);
    }

    #[test]
    fn a_covered_network_takes_no_disk() {
        let (lay, mut others, mine) = office();
        let (me, _) = two_peers();
        others.push(holdings(vec![trunk(25..47, 0..2)]));
        // Experts missing from layers with a trunk in RAM are no disk matter.
        assert_eq!(disk_tramos(&lay, &mine, &others, me, &[], u64::MAX), vec![]);
        // Nor are layers another node already runs from disk.
        let (lay, mut others, mine) = office();
        others.push(on_disk(holdings(vec![]), 25..47));
        assert_eq!(disk_tramos(&lay, &mine, &others, me, &[], u64::MAX), vec![]);
    }

    #[test]
    fn layers_someone_holds_in_ram_leave_the_disk_tramos() {
        let (lay, mut others, mine) = office();
        let (me, _) = two_peers();
        let mine = on_disk(mine, 25..47);
        others.push(holdings(vec![trunk(40..47, 0..4)]));
        let got = disk_tramos(&lay, &mine, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![25..40]);
    }

    /// A node keeps its disk tramo where it is while part of it is still needed,
    /// even if a bigger gap opens on its other side: no downloading it all again.
    #[test]
    fn a_node_keeps_its_disk_tramo_where_it_is() {
        let lay = layout(47, 4);
        let (me, _) = two_peers();
        let others = vec![holdings(vec![trunk(33..47, 0..4)])];
        let mine = holdings(vec![trunk(20..30, 0..4)]);
        // With room for three layers: fresh, the gap after its trunk.
        let room = 3 * one_layer_bytes(4);
        let got = disk_tramos(&lay, &mine, &others, me, &[], room);
        assert_eq!(got, vec![30..33]);
        // Already on disk before its trunk, it stays there.
        let got = disk_tramos(&lay, &on_disk(mine.clone(), 17..20), &others, me, &[], room);
        assert_eq!(got, vec![17..20]);
        // With room for both gaps, both.
        let got = disk_tramos(&lay, &mine, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![0..20, 30..33]);
        // The same without a trunk.
        let mine = on_disk(holdings(vec![]), 30..33);
        let others = vec![
            holdings(vec![trunk(20..30, 0..4)]),
            holdings(vec![trunk(33..47, 0..4)]),
        ];
        let got = disk_tramos(&lay, &mine, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![30..33]);
    }

    /// The office network of 2026-11-19, afternoon: others hold 0..22 in RAM, this
    /// node the trunk 23..26; 22..23 and 26..47 are missing, one on each side.
    fn gaps_both_sides() -> (Layout, Vec<Holdings>, Holdings) {
        let lay = layout(47, 4);
        let others = vec![holdings(vec![trunk(0..22, 0..4)])];
        (lay, others, holdings(vec![trunk(23..26, 0..4)]))
    }

    #[test]
    fn gaps_on_both_sides_of_the_trunk_are_both_taken() {
        let (lay, others, mine) = gaps_both_sides();
        let (me, _) = two_peers();
        let got = disk_tramos(&lay, &mine, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![22..23, 26..47]);
        // Both share the room: 22 layers fit both, 21 only the side after.
        let got = disk_tramos(&lay, &mine, &others, me, &[], 22 * one_layer_bytes(4));
        assert_eq!(got, vec![22..23, 26..47]);
        let got = disk_tramos(&lay, &mine, &others, me, &[], 21 * one_layer_bytes(4));
        assert_eq!(got, vec![26..47]);
    }

    #[test]
    fn the_room_goes_first_to_the_side_already_held() {
        let (lay, others, mine) = gaps_both_sides();
        let (me, _) = two_peers();
        let room = 3 * one_layer_bytes(4);
        // Fresh: after the trunk first.
        let got = disk_tramos(&lay, &mine, &others, me, &[], room);
        assert_eq!(got, vec![26..29]);
        // Holding the layer before, that side first, the rest after.
        let held = on_disk(mine.clone(), 22..23);
        let got = disk_tramos(&lay, &held, &others, me, &[], room);
        assert_eq!(got, vec![22..23, 26..28]);
        // Taking it counts the same.
        let mut taking = mine;
        taking.disk_taking = vec![22..23];
        let got = disk_tramos(&lay, &taking, &others, me, &[], room);
        assert_eq!(got, vec![22..23, 26..28]);
    }

    #[test]
    fn a_node_without_a_trunk_takes_one_disk_tramo() {
        let lay = layout(47, 4);
        let (me, _) = two_peers();
        let others = vec![
            holdings(vec![trunk(0..10, 0..4)]),
            holdings(vec![trunk(20..44, 0..4)]),
        ];
        let got = disk_tramos(&lay, &holdings(vec![]), &others, me, &[], u64::MAX);
        assert_eq!(got, vec![10..20]);
        // Holding the smaller gap, it keeps that one alone.
        let mine = on_disk(holdings(vec![]), 44..47);
        let got = disk_tramos(&lay, &mine, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![44..47]);
    }

    #[test]
    fn a_lower_rival_taking_the_gap_on_disk_wins() {
        let (lay, others, mine) = office();
        let (low, high) = two_peers();
        let rival = Holdings {
            model: "m".into(),
            disk_taking: vec![25..47],
            ..Default::default()
        };
        let got = disk_tramos(
            &lay,
            &mine,
            &others,
            high,
            &[(low, rival.clone())],
            u64::MAX,
        );
        assert_eq!(got, vec![], "the higher PeerId yields");
        let got = disk_tramos(&lay, &mine, &others, low, &[(high, rival)], u64::MAX);
        assert_eq!(got, vec![25..47], "the lower PeerId keeps its pick");
    }

    /// Only RAM takes layers a node already serves from disk: two nodes serving the
    /// same layers on disk both keep them (a harmless duplicate), or both would drop
    /// them and take them again, forever.
    #[test]
    fn a_served_disk_tramo_stays_when_another_node_serves_it_on_disk_too() {
        let (lay, mut others, mine) = office();
        let (me, _) = two_peers();
        others.push(on_disk(holdings(vec![]), 25..47));
        let got = disk_tramos(&lay, &on_disk(mine, 25..47), &others, me, &[], u64::MAX);
        assert_eq!(got, vec![25..47]);
    }

    #[test]
    fn a_lower_rival_taking_on_disk_does_not_take_a_served_tramo() {
        let (lay, others, mine) = office();
        let (low, high) = two_peers();
        let rival = Holdings {
            model: "m".into(),
            disk_taking: vec![25..47],
            ..Default::default()
        };
        let rivals = [(low, rival)];
        let served = on_disk(mine.clone(), 25..47);
        let got = disk_tramos(&lay, &served, &others, high, &rivals, u64::MAX);
        assert_eq!(got, vec![25..47], "what it serves stays");
        let mut taking = mine;
        taking.disk_taking = vec![25..47];
        let got = disk_tramos(&lay, &taking, &others, high, &rivals, u64::MAX);
        assert_eq!(got, vec![], "what it is only taking yields");
    }

    /// RAM always wins over disk: a rival taking layers in RAM covers them, whatever
    /// its PeerId (the RAM rules never yield to a disk tramo).
    #[test]
    fn a_rival_taking_layers_in_ram_covers_them() {
        let (lay, others, mine) = office();
        let (low, high) = two_peers();
        let rival = holdings(vec![trunk(25..30, 0..4)]);
        let got = disk_tramos(&lay, &mine, &others, low, &[(high, rival)], u64::MAX);
        // Nothing glued to its trunk is missing now: only the rest, detached.
        assert_eq!(got, vec![30..47]);
    }

    /// The glue point (red estable 5.4): this node runs trunk 14..25 and 25..47 on
    /// disk; a new node takes 25..35 in RAM, right where the disk was glued.
    fn glue_point() -> (Layout, Vec<Holdings>, Holdings) {
        let (lay, mut others, mine) = office();
        others.push(holdings(vec![trunk(25..35, 0..4)]));
        (lay, others, on_disk(mine, 25..47))
    }

    /// 35..47 is no longer glued to the trunk, but nobody else serves it: the node
    /// keeps its tramo whole, so one call still goes through trunk and disk.
    #[test]
    fn a_disk_tramo_cut_off_by_ram_is_kept_whole() {
        let (lay, others, mine) = glue_point();
        let (me, _) = two_peers();
        let got = disk_tramos(&lay, &mine, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![25..47]);
        // Someone only taking the cut-off part on disk does not serve it yet.
        let mut taking = others.clone();
        taking.push(Holdings {
            model: "m".into(),
            disk_taking: vec![35..47],
            ..Default::default()
        });
        let got = disk_tramos(&lay, &mine, &taking, me, &[], u64::MAX);
        assert_eq!(got, vec![25..47]);
        // RAM at its far end still leaves it.
        let mut far = others;
        far.push(holdings(vec![trunk(40..47, 0..4)]));
        let got = disk_tramos(&lay, &mine, &far, me, &[], u64::MAX);
        assert_eq!(got, vec![25..40]);
        // The same before the trunk.
        let mine = on_disk(holdings(vec![trunk(30..47, 0..4)]), 0..30);
        let others = vec![holdings(vec![trunk(20..30, 0..4)])];
        let got = disk_tramos(&lay, &mine, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![0..30]);
    }

    /// The same glue point with little room keeps the layers nearest the trunk, even
    /// where another node's RAM was: the bridge is transient, but the call stays one.
    #[test]
    fn a_cut_off_tramo_keeps_the_layers_nearest_the_trunk_first() {
        let (lay, others, mine) = glue_point();
        let (me, _) = two_peers();
        let room = 5 * one_layer_bytes(4);
        assert_eq!(
            disk_tramos(&lay, &mine, &others, me, &[], room),
            vec![25..30]
        );
    }

    #[test]
    fn a_cut_off_tramo_goes_once_someone_else_serves_the_rest_on_disk() {
        let (lay, others, mine) = glue_point();
        let (low, high) = two_peers();
        let mut served = others.clone();
        served.push(on_disk(holdings(vec![]), 35..47));
        assert_eq!(
            disk_tramos(&lay, &mine, &served, high, &[], u64::MAX),
            vec![]
        );
        // Part of it served elsewhere: it keeps up to the part nobody else serves.
        let mut part = others.clone();
        part.push(on_disk(holdings(vec![]), 40..47));
        let got = disk_tramos(&lay, &mine, &part, high, &[], u64::MAX);
        assert_eq!(got, vec![25..40]);
        // A rival serving it counts, whatever its PeerId; one only taking it does not,
        // even a lower one (unlike the plan, approved by the user): it keeps serving
        // while the rival downloads.
        let serving = on_disk(holdings(vec![]), 35..47);
        for rival in [(low, serving.clone()), (high, serving)] {
            let got = disk_tramos(&lay, &mine, &others, low.max(high), &[rival], u64::MAX);
            assert_eq!(got, vec![]);
        }
        let taking = Holdings {
            model: "m".into(),
            disk_taking: vec![35..47],
            ..Default::default()
        };
        let got = disk_tramos(&lay, &mine, &others, high, &[(low, taking)], u64::MAX);
        assert_eq!(got, vec![25..47]);
        // Someone serving it on disk where it cannot reach it in one call (cut off
        // from its own trunk too) serves nothing: both keep theirs, none drops.
        let mut cut = others;
        cut.push(on_disk(holdings(vec![trunk(0..1, 0..4)]), 35..47));
        let got = disk_tramos(&lay, &mine, &cut, high, &[], u64::MAX);
        assert_eq!(got, vec![25..47]);
    }

    /// Two nodes serve the same tramo, both cut off by the same RAM: neither reaches the
    /// cut-off part in one call, so neither counts the other, and both keep theirs.
    #[test]
    fn two_cut_off_tramos_both_stay() {
        let (lay, mut others, z1) = glue_point();
        let (me, _) = two_peers();
        let z2 = on_disk(holdings(vec![trunk(20..25, 0..4)]), 25..47);
        others.push(z2.clone());
        assert_eq!(
            disk_tramos(&lay, &z1, &others, me, &[], u64::MAX),
            vec![25..47]
        );
        let others: Vec<Holdings> = (others.into_iter())
            .filter(|h| h.disk.is_empty())
            .chain([z1])
            .collect();
        assert_eq!(
            disk_tramos(&lay, &z2, &others, me, &[], u64::MAX),
            vec![25..47]
        );
    }

    /// The glue point, step by step: W takes the cut-off part on disk while Z still
    /// serves it; once W serves it, Z lets its cut-off tramo go and W keeps its own.
    /// And it stays so: no node flips back.
    #[test]
    fn the_glue_point_settles_on_the_node_glued_to_the_gap() {
        let (lay, mut others, z) = glue_point();
        let (me, _) = two_peers();
        let w = others.pop().unwrap();
        // W takes 35..47 while Z keeps serving 25..47.
        let mut w_taking = w.clone();
        w_taking.disk_taking = vec![35..47];
        let with = |more: &Holdings| [others.clone(), vec![more.clone()]].concat();
        let got = disk_tramos(&lay, &w_taking, &with(&z), me, &[], u64::MAX);
        assert_eq!(got, vec![35..47], "W goes on taking it");
        let got = disk_tramos(&lay, &z, &with(&w_taking), me, &[], u64::MAX);
        assert_eq!(got, vec![25..47], "Z serves it meanwhile");
        // W serves it: Z lets go.
        let w_serving = on_disk(w, 35..47);
        let got = disk_tramos(&lay, &z, &with(&w_serving), me, &[], u64::MAX);
        assert_eq!(got, vec![], "Z lets its cut-off tramo go");
        let got = disk_tramos(&lay, &w_serving, &with(&z), me, &[], u64::MAX);
        assert_eq!(
            got,
            vec![35..47],
            "W keeps it while Z still announces its own"
        );
        // Settled: Z without disk, W serving 35..47. Nobody moves.
        let z_settled = Holdings {
            disk: Vec::new(),
            ..z
        };
        let got = disk_tramos(&lay, &z_settled, &with(&w_serving), me, &[], u64::MAX);
        assert_eq!(got, vec![]);
        let got = disk_tramos(&lay, &w_serving, &with(&z_settled), me, &[], u64::MAX);
        assert_eq!(got, vec![35..47]);
    }

    /// Cut off at the glue point, the trunk lets its last layer go: the tramo grows
    /// over it and still stays whole. The same before the trunk.
    #[test]
    fn a_cut_off_tramo_follows_a_trunk_that_shrank() {
        let (lay, others, z) = glue_point();
        let (me, _) = two_peers();
        let shrunk = Holdings {
            tramos: vec![trunk(14..24, 0..4)],
            ..z
        };
        let got = disk_tramos(&lay, &shrunk, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![24..47]);
        // Before: trunk 30..47 shrunk to 31..47, disk 0..30, someone took 20..30.
        let mine = on_disk(holdings(vec![trunk(31..47, 0..4)]), 0..30);
        let others = vec![holdings(vec![trunk(20..30, 0..4)])];
        let got = disk_tramos(&lay, &mine, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![0..31]);
    }

    /// (c): disk layers count as covered only where their node runs them in one call.
    #[test]
    fn disk_layers_another_node_cannot_reach_count_as_missing() {
        let lay = layout(47, 4);
        let (me, _) = two_peers();
        // X runs trunk 14..20 and 22..47 on disk, cut off from it by this node's
        // 20..22: no call goes through X's trunk and disk, so 22..47 is a gap.
        let x = on_disk(holdings(vec![trunk(14..20, 0..4)]), 22..47);
        let others = vec![holdings(vec![trunk(0..14, 0..4)]), x];
        let mine = holdings(vec![trunk(20..22, 0..4)]);
        let got = disk_tramos(&lay, &mine, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![22..47]);
        // At the glue point, the new node's RAM cuts the other's disk off from its
        // trunk: 35..47 is a gap, glued to the new node, which takes it.
        let (lay, mut others, z) = glue_point();
        let w = others.pop().unwrap();
        others.push(z);
        let got = disk_tramos(&lay, &w, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![35..47]);
        // So does a node without a trunk, whatever lies around its disk layers.
        let others = vec![
            holdings(vec![trunk(0..25, 0..4)]),
            on_disk(holdings(vec![]), 30..47),
        ];
        let w = holdings(vec![trunk(25..35, 0..4)]);
        assert_eq!(disk_tramos(&lay, &w, &others, me, &[], u64::MAX), vec![]);
    }

    /// Two glued tramos cut by other nodes' RAM, plus a detached one past a third
    /// node's RAM: the three fit the protocol's maximum and never touch.
    #[test]
    fn three_tramos_survive_two_cuts_and_a_detached_gap() {
        let lay = layout(47, 4);
        let (me, _) = two_peers();
        let mine = Holdings {
            disk: vec![10..20, 25..40],
            ..holdings(vec![trunk(20..25, 0..4)])
        };
        let others = vec![
            holdings(vec![trunk(12..15, 0..4)]),
            holdings(vec![trunk(30..35, 0..4)]),
            holdings(vec![trunk(40..42, 0..4)]),
        ];
        let got = disk_tramos(&lay, &mine, &others, me, &[], u64::MAX);
        assert_eq!(got, vec![10..20, 25..40, 42..47]);
        assert!(got.len() <= 3);
        assert!(got.windows(2).all(|w| w[0].end < w[1].start));
    }

    /// The PCs of 2026-11-20: A holds 0..19 in RAM with room, B 19..35 and lacks
    /// the memory to run disk layers; 35..40 is missing, glued only to B.
    fn gap_glued_to_a_full_node() -> (Layout, Holdings, Holdings) {
        let lay = layout(40, 4);
        (
            lay,
            holdings(vec![trunk(0..19, 0..4)]),
            holdings(vec![trunk(19..35, 0..4)]),
        )
    }

    #[test]
    fn a_node_bridges_a_gap_away_from_its_trunk_detached() {
        let (lay, a, b) = gap_glued_to_a_full_node();
        let (me, _) = two_peers();
        let others = [b.clone()];
        assert_eq!(
            disk_tramos(&lay, &a, &others, me, &[], u64::MAX),
            vec![35..40]
        );
        // Only with the room its glued tramos leave: here, none glued.
        let room = 2 * one_layer_bytes(4);
        assert_eq!(disk_tramos(&lay, &a, &others, me, &[], room), vec![35..37]);
        // B, glued to the gap, takes it whatever A runs detached.
        let a_runs = on_disk(a.clone(), 35..40);
        assert_eq!(
            disk_tramos(&lay, &b, &[a_runs], me, &[], u64::MAX),
            vec![35..40]
        );
        // With a gap glued to its trunk too, both, the glued one first for the room.
        let others = [holdings(vec![trunk(22..35, 0..4)])];
        assert_eq!(
            disk_tramos(&lay, &a, &others, me, &[], u64::MAX),
            vec![19..22, 35..40]
        );
        let room = 4 * one_layer_bytes(4);
        assert_eq!(
            disk_tramos(&lay, &a, &others, me, &[], room),
            vec![19..22, 35..36]
        );
    }

    /// B shrinks from 19..35 to 19..30: the gap grows down to 30, and A's detached
    /// tramo 35..40 grows down with it, as far as its room goes.
    #[test]
    fn a_detached_tramo_grows_both_ways_with_its_gap() {
        let (lay, a, _) = gap_glued_to_a_full_node();
        let (me, _) = two_peers();
        let others = [holdings(vec![trunk(19..30, 0..4)])];
        let runs = on_disk(a, 35..40);
        assert_eq!(
            disk_tramos(&lay, &runs, &others, me, &[], u64::MAX),
            vec![30..40]
        );
        let room = 7 * one_layer_bytes(4);
        assert_eq!(
            disk_tramos(&lay, &runs, &others, me, &[], room),
            vec![33..40]
        );
        // Up first: holding 32..35 of the gap 30..40, with room for 6 layers it goes
        // up to 38; with room for 9, to 40 and down to 31.
        let runs = on_disk(holdings(vec![trunk(0..19, 0..4)]), 32..35);
        let room = |layers| layers * one_layer_bytes(4);
        let got = disk_tramos(&lay, &runs, &others, me, &[], room(6));
        assert_eq!(got, vec![32..38]);
        let got = disk_tramos(&lay, &runs, &others, me, &[], room(9));
        assert_eq!(got, vec![31..40]);
    }

    #[test]
    fn a_glued_taker_wins_over_a_detached_one() {
        let (lay, a, b) = gap_glued_to_a_full_node();
        let (me, _) = two_peers();
        // B is taking it glued: A takes nothing detached.
        let mut b_taking = b.clone();
        b_taking.disk_taking = vec![35..40];
        assert_eq!(
            disk_tramos(&lay, &a, &[b_taking.clone()], me, &[], u64::MAX),
            vec![]
        );
        // A serves it detached: it keeps it while B only takes it, gives it up once B
        // serves it.
        let a_runs = on_disk(a, 35..40);
        assert_eq!(
            disk_tramos(&lay, &a_runs, &[b_taking], me, &[], u64::MAX),
            vec![35..40]
        );
        let b_runs = on_disk(b.clone(), 35..40);
        assert_eq!(
            disk_tramos(&lay, &a_runs, &[b_runs], me, &[], u64::MAX),
            vec![]
        );
        // And once someone holds it in RAM, or part of it.
        let ram = holdings(vec![trunk(37..40, 0..4)]);
        assert_eq!(
            disk_tramos(&lay, &a_runs, &[b.clone(), ram], me, &[], u64::MAX),
            vec![35..37]
        );
        // A node without a trunk serving it: also glued to nothing, it runs it in one call.
        let lone = on_disk(holdings(vec![]), 35..40);
        assert_eq!(
            disk_tramos(&lay, &a_runs, &[b, lone], me, &[], u64::MAX),
            vec![]
        );
    }

    #[test]
    fn of_two_detached_takers_the_lower_peer_id_keeps_it() {
        let lay = layout(40, 4);
        let (low, high) = two_peers();
        let b = holdings(vec![trunk(20..35, 0..4)]);
        let x = holdings(vec![trunk(0..10, 0..4)]);
        let y = holdings(vec![trunk(10..20, 0..4)]);
        let others = |h: &Holdings| [b.clone(), h.clone()];
        // Both pick it, neither taking yet.
        assert_eq!(
            disk_tramos(&lay, &x, &others(&y), low, &[], u64::MAX),
            vec![35..40]
        );
        assert_eq!(
            disk_tramos(&lay, &y, &others(&x), high, &[], u64::MAX),
            vec![35..40]
        );
        // Both taking it, as rivals: the higher yields, the lower keeps it.
        let taking = |h: &Holdings| Holdings {
            disk_taking: vec![35..40],
            ..h.clone()
        };
        let b = std::slice::from_ref(&b);
        let got = disk_tramos(&lay, &taking(&y), b, high, &[(low, taking(&x))], u64::MAX);
        assert_eq!(got, vec![]);
        let got = disk_tramos(&lay, &taking(&x), b, low, &[(high, taking(&y))], u64::MAX);
        assert_eq!(got, vec![35..40]);
    }

    #[test]
    fn detached_tramos_get_room_last() {
        let mine = on_disk(holdings(vec![trunk(10..20, 0..4)]), 20..25);
        assert!(detached(&mine, &(30..35)));
        assert!(!detached(&mine, &(20..25)));
        assert!(!detached(&mine, &(5..10)));
        assert!(!detached(&holdings(vec![]), &(30..35)));
        assert!(disk_order(&mine, &(5..10)) < disk_order(&mine, &(30..35)));
    }

    #[test]
    fn glm_disk_bytes_skip_the_dense_layer() {
        let lay = glm_layout(4, 8);
        assert_eq!(layer_bytes(&lay, 0..1), TRUNK);
        assert_eq!(layer_bytes(&lay, 0..2), 2 * TRUNK + 8 * EXPERT);
        assert_eq!(disk_work_bytes(&lay, 0..1), TRUNK);
        assert_eq!(disk_work_bytes(&lay, 0..4), TRUNK + EXPERT);
        assert_eq!(disk_work_bytes(&lay, 2..2), 0);
    }

    #[test]
    fn the_largest_trunk_piece_is_one_layer() {
        assert_eq!(largest_trunk_bytes(&layout(24, 8)), TRUNK);
        assert_eq!(largest_trunk_bytes(&layout(0, 0)), 0);
    }

    /// The experts of one layer move to or from the GPU apart from their trunk.
    #[test]
    fn the_largest_experts_are_one_layers_worth() {
        assert_eq!(largest_experts_bytes(&layout(24, 8)), 8 * EXPERT);
        assert_eq!(largest_experts_bytes(&layout(3, 0)), 0);
        assert_eq!(largest_experts_bytes(&glm_layout(4, 8)), 8 * EXPERT);
        assert_eq!(largest_experts_bytes(&layout(0, 0)), 0);
    }
}
