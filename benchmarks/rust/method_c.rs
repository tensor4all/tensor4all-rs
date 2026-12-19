//! Prototype of per-term output partitions ("Method C", tensor4all-meta#194).
//!
//! The input patches form a binary tree over their site prefixes, so every merge
//! joins two true siblings. Each k term carries its own dyadic r partition: a
//! merge takes the common refinement of its children's partitions, and a box is
//! split only while its compressed bond exceeds the cap, on the axis whose two
//! children store fewer parameters. Level 0 is the library's isometric transform.
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    },
};

use tensor4all_partitionedtreetn::reconstruction::truncate_toward_allowance_on_session;

use super::*;

type Sub = SubDomainTreeTN<usize>;
/// Per axis: number of fixed leading r bits and their value.
type RBox = Vec<(usize, usize)>;
/// A half box, its uncompressed part and, if known, its compressed value.
type DeepBox = (RBox, Option<Sub>, f64, (Option<Sub>, f64));
/// Share of a box budget the deep search may spend on reducing its inputs.
const REDUCE: f64 = 1e-3;
type Half = (RBox, Option<Sub>, Option<(Option<Sub>, f64)>);

/// One term's r partition; a leaf without a value is below its budget.
enum RTree {
    Leaf(Option<Sub>),
    Split(usize, Box<[RTree; 2]>),
}

/// When a box is split.
#[derive(Clone, Copy)]
enum Rule {
    /// While its bond exceeds a fixed cap.
    Cap(usize),
    /// While the two halves cost less than the box: sum of chi^3 over bonds,
    /// the work of the merges still to come. No cap.
    Work,
    /// While the two halves store fewer parameters. No cap.
    Params(Probe),
    /// As `Params`, but looks all the way down: split every box until no split
    /// can pay, then keep a split only where the best halves store less.
    Deep,
    /// `Deep` limited to this many levels, for a merged box that stores more
    /// than the larger of its two children did.
    Look(usize),
    /// `Params(Grown)` on Level 0, then a cap at the median bond of the
    /// compressed Level 0 images.
    Level0,
}

/// How [`Rule::Params`] looks for a split that pays.
#[derive(Clone, Copy, PartialEq)]
enum Probe {
    /// Compress both halves of every axis from the uncompressed box.
    Full,
    /// Estimate from the compressed box, then compress only the best axis from
    /// the uncompressed one.
    Cheap,
    /// As `Cheap`, and only for a merged box that stores more than the larger
    /// of its two children did.
    Grown,
}

impl Rule {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "work" => Self::Work,
            "params" => Self::Params(Probe::Full),
            "cheap" => Self::Params(Probe::Cheap),
            "deep" => Self::Deep,
            "level0" => Self::Level0,
            look if look.starts_with("look:") => Self::Look(look[5..].parse()?),
            "grown" => Self::Params(Probe::Grown),
            cap => Self::Cap(cap.parse()?),
        })
    }

    /// What the choice between a box, its halves and the axes compares.
    fn cost(self, value: &Sub) -> f64 {
        match self {
            Self::Work => value
                .data()
                .link_dims()
                .iter()
                .map(|&chi| (chi as f64).powi(3))
                .sum(),
            Self::Cap(_) | Self::Params(_) | Self::Deep | Self::Look(_) | Self::Level0 => {
                parameters(value) as f64
            }
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Stats {
    nodes: usize,
    active: usize,
    max_bond: usize,
    transient: usize,
    params: usize,
    cubes: f64,
    splits: usize,
    error: f64,
    node_seconds: f64,
}

impl Stats {
    fn add(&mut self, other: Self) {
        self.nodes += other.nodes;
        self.active += other.active;
        self.max_bond = self.max_bond.max(other.max_bond);
        self.transient = self.transient.max(other.transient);
        self.params += other.params;
        self.cubes += other.cubes;
        self.splits += other.splits;
        self.error += other.error;
        self.node_seconds += other.node_seconds;
    }
}

struct Node<'a, 's> {
    layout: Layout,
    sites: &'a [DynIndex],
    rule: Rule,
    /// Absolute L2 error this node may make over the whole r domain.
    budget: f64,
    session: &'a mut Session<'s>,
    stats: Stats,
    error2: f64,
    joins: usize,
    join_error: f64,
    /// Boxes the deep search looked at.
    visited: usize,
    /// The box under test: bond before any split, whether halves were tried,
    /// and the first split axis.
    trial: (usize, bool, Option<usize>),
    log: Vec<Candidate>,
}

/// One box as it was before any further r split, and what became of it.
struct Candidate {
    /// Output bits fixed per axis.
    fixed: Vec<usize>,
    /// Whether both children were nonzero here.
    pair: bool,
    transient: usize,
    bond: usize,
    probed: bool,
    axis: Option<usize>,
    boxes: usize,
    cubes: f64,
}

/// Totals of the candidates with the same height and width products.
#[derive(Default)]
struct Bin {
    count: usize,
    pairs: usize,
    zero: usize,
    probed: usize,
    split: [usize; 2],
    bond_sum: usize,
    bond_max: usize,
    transient_max: usize,
    cubes_before: f64,
    cubes_kept: f64,
    boxes_kept: usize,
}

impl Node<'_, '_> {
    fn projector(&self, region: &RBox) -> Result<Projector> {
        let mut pairs = Vec::new();
        for (axis, &(depth, value)) in region.iter().enumerate() {
            for p in 0..depth {
                let site = self.layout.dims * (self.layout.bits - 1 - p) + axis;
                pairs.push((self.sites[site].clone(), (value >> (depth - 1 - p)) & 1));
            }
        }
        Ok(Projector::from_pairs(pairs)?)
    }

    fn project(&mut self, value: &Sub, region: &RBox) -> Result<Option<Sub>> {
        let projector = self.projector(region)?;
        Ok(value.project_on_session(&projector, self.session)?)
    }

    /// Compress a box within its volume share of the node budget.
    fn compress(&mut self, value: &Sub, region: &RBox) -> Result<(Option<Sub>, f64)> {
        let bits: usize = region.iter().map(|r| r.0).sum();
        let budget = self.budget * 0.5f64.powf(bits as f64 / 2.0);
        let norm = value.norm_on_session(self.session)?;
        if norm <= budget {
            return Ok((None, norm));
        }
        let (candidate, residual) =
            truncate_toward_allowance_on_session(value, &0, budget, self.session)?;
        Ok((Some(candidate), residual))
    }

    /// Both halves of `source` along `axis`, compressed, and their total cost.
    fn halves(&mut self, source: &Sub, region: &RBox, axis: usize) -> Result<(f64, Vec<Half>)> {
        let mut total = 0.0;
        let mut halves: Vec<Half> = Vec::with_capacity(2);
        for side in 0..2 {
            let child = half(region, axis, side);
            let part = self.project(source, &child)?;
            let done = match &part {
                Some(part) => Some(self.compress(part, &child)?),
                None => None,
            };
            total += done
                .as_ref()
                .and_then(|d| d.0.as_ref())
                .map_or(0.0, |v| self.rule.cost(v));
            halves.push((child, part, done));
        }
        Ok((total, halves))
    }

    /// Both halves of `source` along `axis`, each first reduced to the rank it
    /// needs at a small fraction of its budget, so that deep boxes do not drag
    /// the bonds of the whole. Returns box, reduced part, what it lost, and the
    /// compressed part with its residual.
    fn reduced_halves(&mut self, source: &Sub, region: &RBox, axis: usize) -> Result<Vec<DeepBox>> {
        (0..2)
            .map(|side| {
                let child = half(region, axis, side);
                let Some(part) = self.project(source, &child)? else {
                    return Ok((child, None, 0.0, (None, 0.0)));
                };
                let full = self.budget;
                self.budget = full * REDUCE;
                let reduced = self.compress(&part, &child);
                self.budget = full;
                let (part, lost) = reduced?;
                let done = match &part {
                    Some(part) => self.compress(part, &child)?,
                    None => (None, 0.0),
                };
                Ok((child, part, lost, done))
            })
            .collect()
    }

    /// With any rule but `Deep`, stops at the first split that does not pay.
    ///
    /// The cheapest partition of `region` along greedily chosen axes, with its
    /// parameter count and squared error. `done` is the compressed whole box and
    /// `lost` what `source` already lacks.
    ///
    /// A chain of bond one is the smallest nonzero term, so a box that stores at
    /// most twice that cannot gain from a split that keeps both halves.
    fn deep(
        &mut self,
        region: &RBox,
        source: Option<Sub>,
        lost: f64,
        done: (Option<Sub>, f64),
        levels: usize,
    ) -> Result<(RTree, f64, f64)> {
        let (value, residual) = done;
        let error = (residual + lost).powi(2);
        let own = value.as_ref().map_or(0.0, |v| self.rule.cost(v));
        let (Some(source), Some(value)) = (source, value) else {
            return Ok((RTree::Leaf(None), 0.0, error));
        };
        self.visited += 1;
        let axes: Vec<usize> = (0..region.len())
            .filter(|&a| region[a].0 < self.layout.bits)
            .collect();
        let smallest = (2 * self.layout.sites()) as f64;
        let mut guess: Option<(f64, usize)> = None;
        if levels > 0 && own > 2.0 * smallest {
            if let [only] = axes[..] {
                guess = Some((0.0, only));
            } else {
                for axis in axes {
                    let (total, _) = self.halves(&value, region, axis)?;
                    if guess.is_none_or(|g| total < g.0) {
                        guess = Some((total, axis));
                    }
                }
            }
        }
        let one_look = !matches!(self.rule, Rule::Deep | Rule::Look(_));
        if let Some((_, axis)) = guess.filter(|g| !one_look || g.0 < own) {
            let halves = self.reduced_halves(&source, region, axis)?;
            let now: f64 = halves
                .iter()
                .filter_map(|h| h.3 .0.as_ref())
                .map(|v| self.rule.cost(v))
                .sum();
            if one_look && now >= own {
                return Ok((RTree::Leaf(Some(value)), own, error));
            }
            drop(source);
            let mut children = Vec::with_capacity(2);
            let (mut total, mut error2) = (0.0, 0.0);
            for (child, part, less, done) in halves {
                let (tree, cost, error) = self.deep(&child, part, lost + less, done, levels - 1)?;
                total += cost;
                error2 += error;
                children.push(tree);
            }
            if total < own {
                let right = children.pop().context("two halves")?;
                let left = children.pop().context("two halves")?;
                self.stats.splits += 1;
                return Ok((RTree::Split(axis, Box::new([left, right])), total, error2));
            }
        }
        Ok((RTree::Leaf(Some(value)), own, error))
    }

    /// Re-partition a finished result within this node's budget: search every
    /// box to full depth, and join siblings where the whole stores no more.
    ///
    /// Every candidate is compressed from the unreduced input, so the squared
    /// error returned bounds the change of the result. The last value is that
    /// input on `region`, absent where a join below did not pay.
    fn finish(&mut self, tree: RTree, region: &RBox) -> Result<(RTree, f64, f64, Option<Sub>)> {
        match tree {
            RTree::Leaf(None) => Ok((RTree::Leaf(None), 0.0, 0.0, None)),
            RTree::Leaf(Some(source)) => {
                let done = self.compress(&source, region)?;
                let (tree, cost, error2) =
                    self.deep(region, Some(source.clone()), 0.0, done, usize::MAX)?;
                Ok((tree, cost, error2, Some(source)))
            }
            RTree::Split(axis, children) => {
                let [low, high] = *children;
                let empty = [&low, &high].map(|c| matches!(c, RTree::Leaf(None)));
                let low = self.finish(low, &half(region, axis, 0))?;
                let high = self.finish(high, &half(region, axis, 1))?;
                let (total, error2) = (low.1 + high.1, low.2 + high.2);
                let split = RTree::Split(axis, Box::new([low.0, high.0]));
                if (low.3.is_none() && !empty[0]) || (high.3.is_none() && !empty[1]) {
                    return Ok((split, total, error2, None));
                }
                let projector = self.projector(region)?;
                let mut joined: Option<Sub> = None;
                for part in [low.3, high.3].into_iter().flatten() {
                    let part =
                        Sub::new_on_session(part.into_data(), projector.clone(), self.session)?;
                    joined = Some(match joined {
                        Some(sum) => sum.add_on_session(&part, self.session)?,
                        None => part,
                    });
                }
                let Some(joined) = joined else {
                    return Ok((split, total, error2, None));
                };
                let (value, residual) = self.compress(&joined, region)?;
                let own = value.as_ref().map_or(0.0, |v| self.rule.cost(v));
                if own <= total {
                    self.joins += 1;
                    return Ok((RTree::Leaf(value), own, residual * residual, Some(joined)));
                }
                Ok((split, total, error2, None))
            }
        }
    }

    /// Count the kept boxes of a finished partition.
    fn tally(&mut self, tree: &RTree) {
        match tree {
            RTree::Leaf(None) => {}
            RTree::Leaf(Some(value)) => {
                let bond = value.max_bond_dim();
                self.stats.active += 1;
                self.stats.max_bond = self.stats.max_bond.max(bond);
                self.stats.params += parameters(value);
                self.stats.cubes += (bond as f64).powi(3);
            }
            RTree::Split(_, children) => children.iter().for_each(|c| self.tally(c)),
        }
    }

    /// [`Self::refine`] for a box that was not tested before, with a log entry.
    fn candidate(
        &mut self,
        region: &RBox,
        source: Option<Sub>,
        pair: bool,
        before: Option<usize>,
    ) -> Result<RTree> {
        let transient = source.as_ref().map_or(0, Sub::max_bond_dim);
        let (boxes, cubes) = (self.stats.active, self.stats.cubes);
        self.trial = (0, false, None);
        let nonzero = source.is_some();
        let tree = self.refine(region, source, None, before)?;
        let (bond, probed, axis) = self.trial;
        if nonzero {
            self.log.push(Candidate {
                fixed: region.iter().map(|axis| axis.0).collect(),
                pair,
                transient,
                bond,
                probed,
                axis,
                boxes: self.stats.active - boxes,
                cubes: self.stats.cubes - cubes,
            });
        }
        Ok(tree)
    }

    /// Compress `source` on `region`, splitting while the bond exceeds the cap.
    /// `ready` is the compressed box when the caller has already computed it,
    /// `before` the parameters of the larger child of a merged box.
    fn refine(
        &mut self,
        region: &RBox,
        source: Option<Sub>,
        ready: Option<(Option<Sub>, f64)>,
        before: Option<usize>,
    ) -> Result<RTree> {
        let Some(source) = source else {
            return Ok(RTree::Leaf(None));
        };
        let top = ready.is_none();
        let (value, residual) = match ready {
            Some(done) => done,
            None => self.compress(&source, region)?,
        };
        let levels = match self.rule {
            Rule::Deep => Some(usize::MAX),
            Rule::Look(levels) => {
                let own = value.as_ref().map_or(0, parameters);
                let grown = before.is_none_or(|b| own > b);
                Some(if grown { levels } else { 0 })
            }
            _ => None,
        };
        if let Some(levels) = levels {
            let bond = value.as_ref().map_or(0, Sub::max_bond_dim);
            let (tree, _, error2) =
                self.deep(region, Some(source), 0.0, (value, residual), levels)?;
            let axis = match &tree {
                RTree::Split(axis, _) => Some(*axis),
                RTree::Leaf(_) => None,
            };
            self.trial = (bond, levels > 0, axis);
            self.error2 += error2;
            self.tally(&tree);
            return Ok(tree);
        }
        let bond = value.as_ref().map_or(0, Sub::max_bond_dim);
        let axes: Vec<usize> = (0..region.len())
            .filter(|&a| region[a].0 < self.layout.bits)
            .collect();
        // A capped box splits without comparison; otherwise the halves must be
        // cheaper than this value, so keep it until they are known.
        let limit = match self.rule {
            Rule::Cap(cap) => (bond > cap).then_some(f64::INFINITY),
            rule => value
                .as_ref()
                .filter(|v| v.max_bond_dim() > 1)
                .map(|v| rule.cost(v)),
        };
        let probe = match self.rule {
            Rule::Params(probe) => probe,
            Rule::Level0 => Probe::Grown,
            Rule::Cap(_) | Rule::Work | Rule::Deep | Rule::Look(_) => Probe::Full,
        };
        let limit =
            limit.filter(|&cost| probe != Probe::Grown || before.is_none_or(|b| cost > b as f64));
        if top {
            self.trial = (bond, limit.is_some(), None);
        }
        let mut best: Option<(f64, usize, Vec<Half>)> = None;
        if let Some(limit) = limit {
            if probe == Probe::Full {
                for axis in axes {
                    let (total, halves) = self.halves(&source, region, axis)?;
                    if total < best.as_ref().map_or(limit, |b| b.0) {
                        best = Some((total, axis, halves));
                    }
                }
            } else if let Some(value) = &value {
                let mut guess: Option<(f64, usize)> = None;
                for axis in axes {
                    let (total, _) = self.halves(value, region, axis)?;
                    if total < guess.map_or(limit, |g| g.0) {
                        guess = Some((total, axis));
                    }
                }
                if let Some((_, axis)) = guess {
                    let (total, halves) = self.halves(&source, region, axis)?;
                    if total < limit {
                        best = Some((total, axis, halves));
                    }
                }
            }
        }
        let Some((_, axis, halves)) = best else {
            self.error2 += residual * residual;
            if let Some(value) = &value {
                self.stats.active += 1;
                self.stats.max_bond = self.stats.max_bond.max(bond);
                self.stats.params += parameters(value);
                self.stats.cubes += (bond as f64).powi(3);
            }
            return Ok(RTree::Leaf(value));
        };
        if top {
            self.trial.2 = Some(axis);
        }
        drop(value);
        drop(source);
        self.stats.splits += 1;
        let mut children = Vec::with_capacity(2);
        for (child, part, done) in halves {
            children.push(self.refine(&child, part, done, None)?);
        }
        let right = children.pop().context("two halves")?;
        let left = children.pop().context("two halves")?;
        Ok(RTree::Split(axis, Box::new([left, right])))
    }

    /// Restrict a child's partition of `region` to one half of it.
    fn restrict(&mut self, tree: RTree, region: &RBox, axis: usize) -> Result<[RTree; 2]> {
        match tree {
            RTree::Leaf(None) => Ok([RTree::Leaf(None), RTree::Leaf(None)]),
            RTree::Leaf(Some(value)) => {
                let left = self.project(&value, &half(region, axis, 0))?;
                let right = self.project(&value, &half(region, axis, 1))?;
                Ok([RTree::Leaf(left), RTree::Leaf(right)])
            }
            RTree::Split(own, children) if own == axis => Ok(*children),
            RTree::Split(own, children) => {
                let [first, second] = *children;
                let [a, b] = self.restrict(first, &half(region, own, 0), axis)?;
                let [c, d] = self.restrict(second, &half(region, own, 1), axis)?;
                Ok([
                    RTree::Split(own, Box::new([a, c])),
                    RTree::Split(own, Box::new([b, d])),
                ])
            }
        }
    }

    /// Sum two siblings on the common refinement of their partitions.
    fn merge(&mut self, region: &RBox, left: RTree, right: RTree) -> Result<RTree> {
        let axis = match (&left, &right) {
            (RTree::Leaf(_), RTree::Leaf(_)) => None,
            (RTree::Split(a, _), RTree::Leaf(_)) | (RTree::Leaf(_), RTree::Split(a, _)) => Some(*a),
            (RTree::Split(a, _), RTree::Split(b, _)) => Some(*a.min(b)),
        };
        if let Some(axis) = axis {
            let [l0, l1] = self.restrict(left, region, axis)?;
            let [r0, r1] = self.restrict(right, region, axis)?;
            let low = self.merge(&half(region, axis, 0), l0, r0)?;
            let high = self.merge(&half(region, axis, 1), l1, r1)?;
            return Ok(RTree::Split(axis, Box::new([low, high])));
        }
        let (RTree::Leaf(left), RTree::Leaf(right)) = (left, right) else {
            unreachable!("split trees were handled above")
        };
        let before = left
            .as_ref()
            .map_or(0, parameters)
            .max(right.as_ref().map_or(0, parameters));
        let pair = left.is_some() && right.is_some();
        let sum = match (left, right) {
            (Some(left), Some(right)) => Some(left.add_on_session(&right, self.session)?),
            (one, other) => one.or(other),
        };
        if let Some(sum) = &sum {
            self.stats.transient = self.stats.transient.max(sum.max_bond_dim());
        }
        self.candidate(region, sum, pair, Some(before))
    }
}

impl Node<'_, '_> {
    /// Rejoin sibling boxes bottom-up (Method D) where the joined box stays
    /// within the cap and stores no more parameters than its two halves.
    ///
    /// A joined box is compressed again within its volume share of the node
    /// budget, on top of what its halves already lost.
    fn coarsen(&mut self, tree: RTree, region: &RBox) -> Result<RTree> {
        let RTree::Split(axis, children) = tree else {
            return Ok(tree);
        };
        let [low, high] = *children;
        let low = self.coarsen(low, &half(region, axis, 0))?;
        let high = self.coarsen(high, &half(region, axis, 1))?;
        let (low, high) = match (low, high) {
            (RTree::Leaf(None), RTree::Leaf(None)) => return Ok(RTree::Leaf(None)),
            (RTree::Leaf(low), RTree::Leaf(high)) => (low, high),
            (low, high) => return Ok(RTree::Split(axis, Box::new([low, high]))),
        };
        let stored = low.as_ref().map_or(0, parameters) + high.as_ref().map_or(0, parameters);
        let projector = self.projector(region)?;
        let mut joined: Option<Sub> = None;
        for part in [&low, &high].into_iter().flatten() {
            let part = Sub::new_on_session(part.data().clone(), projector.clone(), self.session)?;
            joined = Some(match joined {
                Some(sum) => sum.add_on_session(&part, self.session)?,
                None => part,
            });
        }
        let joined = joined.context("one half holds a value")?;
        let (value, residual) = self.compress(&joined, region)?;
        let bond = value.as_ref().map_or(0, Sub::max_bond_dim);
        let fits = match self.rule {
            Rule::Cap(cap) => bond <= cap,
            Rule::Work | Rule::Params(_) | Rule::Deep | Rule::Look(_) | Rule::Level0 => true,
        };
        if fits && value.as_ref().map_or(0, parameters) <= stored {
            self.joins += 1;
            self.join_error += residual;
            return Ok(RTree::Leaf(value));
        }
        Ok(RTree::Split(
            axis,
            Box::new([RTree::Leaf(low), RTree::Leaf(high)]),
        ))
    }
}

fn half(region: &RBox, axis: usize, side: usize) -> RBox {
    let mut child = region.clone();
    child[axis] = (region[axis].0 + 1, 2 * region[axis].1 + side);
    child
}

/// The stored boxes of a partition.
fn visit(tree: &RTree, out: &mut Vec<Sub>) {
    match tree {
        RTree::Leaf(value) => out.extend(value.clone()),
        RTree::Split(_, children) => children.iter().for_each(|c| visit(c, out)),
    }
}

fn collect(tree: RTree, out: &mut Vec<Sub>) {
    match tree {
        RTree::Leaf(value) => out.extend(value),
        RTree::Split(_, children) => {
            for child in *children {
                collect(child, out);
            }
        }
    }
}

enum Source {
    Image(Sub),
    Pair(RTree, RTree),
}

struct Job {
    prefix: Vec<usize>,
    source: Source,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    name: &str,
    bits: usize,
    temperature: f64,
    eps: f64,
    cap: usize,
    lanes_count: usize,
    work_rule: &str,
    final_rule: &str,
    policy: &str,
) -> Result<()> {
    // A trailing "+d" rejoins r boxes of the final result.
    // "+f" instead measures the error before the last compression, which then
    // gets everything that is left of the allowance.
    let (policy, coarsen, finish) = match (policy.strip_suffix("+d"), policy.strip_suffix("+f")) {
        (Some(base), _) => (base, true, false),
        (_, Some(base)) => (base, false, true),
        _ => (policy, false, false),
    };
    let (mut work, last) = (Rule::parse(work_rule)?, Rule::parse(final_rule)?);
    let model = Model::parse(name)?;
    let layout = Layout {
        dims: model.dims(),
        bits,
    };
    let size = 1usize << bits;
    let grid = || -> Vec<Complex64> {
        (0..1usize << layout.sites())
            .map(|natural| {
                let k: Vec<f64> = (0..layout.dims)
                    .map(|axis| {
                        let n = (natural >> (bits * (layout.dims - 1 - axis))) & (size - 1);
                        2.0 * PI * n as f64 / size as f64
                    })
                    .collect();
                model.green(&k, temperature)
            })
            .collect()
    };
    let begin = Instant::now();
    let g = grid();
    let norm2: f64 = g.iter().map(Complex64::norm_sqr).sum();
    let sites: Vec<DynIndex> = (0..layout.sites()).map(|_| DynIndex::new_dyn(2)).collect();
    let axes: Vec<Vec<DynIndex>> = (0..layout.dims)
        .map(|axis| layout.axis_sites(axis).map(|s| sites[s].clone()).collect())
        .collect();
    let total2 = (INPUT_FRACTION * eps).powi(2) * norm2;
    let patches = build_patches_from(
        &g,
        layout,
        &sites,
        total2,
        cap,
        // PATCH_START is for checking that the skipped boxes change nothing.
        match std::env::var("PATCH_START") {
            Ok(depth) => depth.parse()?,
            Err(_) => layout.sites().saturating_sub(22),
        },
        lanes_count,
    )?;
    drop(g);
    let input_seconds = begin.elapsed().as_secs_f64();
    let input_rss = peak_rss_gib();
    // Restart the peak, so that it describes the transform and not its input.
    std::fs::write("/proc/self/clear_refs", "5")?;
    let state =
        PartitionedTreeTN::from_subdomains(patches.iter().map(|p| p.tree.clone()).collect())?;

    // |F_K|^2 of every tree node. The transform is unitary and input patches are
    // orthogonal, so a node's norm is the norm of the input below it.
    let mut weights = BTreeMap::<Vec<usize>, f64>::new();
    let mut heights = BTreeMap::<Vec<usize>, usize>::new();
    for patch in &patches {
        let weight = patch.tree.norm()?.powi(2);
        for depth in 0..=patch.prefix.len() {
            let node = patch.prefix[..depth].to_vec();
            *weights.entry(node.clone()).or_default() += weight;
            let height = heights.entry(node).or_default();
            *height = (*height).max(patch.prefix.len() - depth);
        }
    }
    let rounds = heights[&Vec::new()] + 1;
    let mut patch_depths = BTreeMap::<String, usize>::new();
    for patch in &patches {
        *patch_depths
            .entry(format!("{:02}", patch.prefix.len()))
            .or_default() += 1;
    }
    // TT-SVD projects orthogonally, so the lost norm is the input error.
    let input_error = ((norm2 - weights[&Vec::new()]).max(0.0) / norm2).sqrt();

    let mut lanes = TenferroLanes::new((0..lanes_count).map(|_| CpuEngine::serial()).collect())?;
    let begin = Instant::now();
    let level0 = transform(&mut lanes, &state, &axes, eps, lanes_count, Some(0))?;
    let level0_seconds = begin.elapsed().as_secs_f64();
    let allowance = level0.report().absolute_tolerance;
    let application_error = level0.report().error_bound;
    let mut remaining = allowance - application_error;
    let norm = weights[&Vec::new()].sqrt();
    // Certified policies split the allowance over the rounds in proportion to
    // S_h^p, where S_h sums the node norms |F_K| of round h, and inside a round in
    // proportion to |F_K|. Node errors then add to at most the allowance by the
    // triangle inequality, and what a round does not spend passes to later rounds.
    let power = match policy {
        "cert" => Some(1.0),
        "half" => Some(0.5),
        "round" => Some(0.0),
        // Not certified: assumes node errors add in quadrature.
        "quad" => None,
        other => {
            return Err(anyhow!(
                "unknown budget policy {other}; use cert, half, round or quad"
            ))
        }
    };
    let mut round_norms = vec![0.0f64; rounds];
    for (node, height) in &heights {
        round_norms[*height] += weights[node].sqrt();
    }
    let quadrature = remaining / (norm * (rounds as f64).sqrt());
    let mut ready: BTreeMap<Vec<usize>, RTree> = BTreeMap::new();
    let mut waves: Vec<Vec<Vec<usize>>> = vec![Vec::new(); rounds];
    for (node, height) in &heights {
        waves[*height].push(node.clone());
    }
    let mut images: BTreeMap<Vec<usize>, Sub> = level0
        .items()
        .map(|(input, _, term)| {
            let prefix = sites.iter().map_while(|s| input.get(s)).collect();
            (prefix, term.clone())
        })
        .collect();
    let image_bond = images.values().map(Sub::max_bond_dim).max().unwrap_or(0);
    let image_params: usize = images.values().map(parameters).sum();
    let image_cubes: f64 = images
        .values()
        .map(|v| (v.max_bond_dim() as f64).powi(3))
        .sum();
    drop(level0);
    eprintln!(
        "level 0 done: {} patches, {level0_seconds:.1} s",
        patches.len()
    );

    let begin = Instant::now();
    let mut rows = Vec::new();
    let mut live_rows: Vec<(usize, usize)> = Vec::new();
    let mut bins: BTreeMap<(usize, Vec<i64>), Bin> = BTreeMap::new();
    for (height, wave) in waves.into_iter().enumerate() {
        let wave_begin = Instant::now();
        let scale = match power {
            Some(p) => {
                let left: f64 = round_norms[height..].iter().map(|n| n.powf(p)).sum();
                remaining * round_norms[height].powf(p) / left / round_norms[height]
            }
            None => quadrature,
        };
        let mut jobs = Vec::with_capacity(wave.len());
        for prefix in wave {
            let source = if let Some(image) = images.remove(&prefix) {
                Source::Image(image)
            } else {
                let mut take = |bit| {
                    let mut child = prefix.clone();
                    child.push(bit);
                    ready.remove(&child).context("missing sibling")
                };
                Source::Pair(take(0)?, take(1)?)
            };
            jobs.push(Mutex::new(Some(Job { prefix, source })));
        }
        let next = AtomicUsize::new(0);
        let results = std::thread::scope(|scope| -> Result<Vec<_>> {
            let workers: Vec<_> = (0..lanes_count)
                .map(|_| {
                    scope.spawn(
                        || -> Result<Vec<(Vec<usize>, RTree, Stats, Vec<Candidate>)>> {
                            let mut engine = CpuEngine::serial();
                            let mut session = Session::new(&mut engine);
                            let mut done = Vec::new();
                            while let Some(slot) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                                let job = slot
                                    .lock()
                                    .map_err(|_| anyhow!("a worker panicked"))?
                                    .take()
                                    .context("job taken twice")?;
                                let start = Instant::now();
                                let mut node = Node {
                                    layout,
                                    sites: &sites,
                                    rule: if job.prefix.is_empty() && !finish {
                                        last
                                    } else {
                                        work
                                    },
                                    budget: scale * weights[&job.prefix].sqrt(),
                                    session: &mut session,
                                    stats: Stats::default(),
                                    error2: 0.0,
                                    joins: 0,
                                    join_error: 0.0,
                                    visited: 0,
                                    trial: (0, false, None),
                                    log: Vec::new(),
                                };
                                let root: RBox = vec![(0, 0); layout.dims];
                                let tree = match job.source {
                                    Source::Image(image) => {
                                        node.candidate(&root, Some(image), false, None)?
                                    }
                                    Source::Pair(a, b) => node.merge(&root, a, b)?,
                                };
                                if node.visited > 0 && job.prefix.is_empty() {
                                    eprintln!("deep search looked at {} boxes", node.visited);
                                }
                                node.stats.nodes = 1;
                                node.stats.error = node.error2.sqrt();
                                node.stats.node_seconds = start.elapsed().as_secs_f64();
                                done.push((job.prefix, tree, node.stats, node.log));
                            }
                            Ok(done)
                        },
                    )
                })
                .collect();
            let mut all = Vec::new();
            for worker in workers {
                all.extend(worker.join().map_err(|_| anyhow!("a worker panicked"))??);
            }
            Ok(all)
        })?;
        let mut stats = Stats::default();
        if height == 0 && matches!(work, Rule::Level0) {
            let mut bonds: Vec<usize> = results
                .iter()
                .flat_map(|r| &r.3)
                .map(|c| c.bond)
                .filter(|&b| b > 0)
                .collect();
            bonds.sort_unstable();
            let cap = *bonds.get(bonds.len() / 2).context("no Level 0 image")?;
            eprintln!("cap from Level 0: {cap}");
            work = Rule::Cap(cap);
        }
        for (prefix, tree, one, log) in results {
            // Widths multiply to 2^(2 bits - fixed k bits - fixed r bits), over N.
            let free: Vec<i64> = (0..layout.dims)
                .map(|axis| {
                    let fixed = layout
                        .axis_sites(axis)
                        .filter(|&s| s < prefix.len())
                        .count();
                    (bits - fixed) as i64
                })
                .collect();
            for c in log {
                let eta: Vec<i64> = free
                    .iter()
                    .zip(&c.fixed)
                    .map(|(k, &r)| k - r as i64)
                    .collect();
                let bin = bins.entry((height, eta)).or_default();
                bin.count += 1;
                bin.pairs += c.pair as usize;
                bin.zero += (c.bond == 0) as usize;
                bin.probed += c.probed as usize;
                if let Some(axis) = c.axis {
                    bin.split[axis] += 1;
                }
                bin.bond_sum += c.bond;
                bin.bond_max = bin.bond_max.max(c.bond);
                bin.transient_max = bin.transient_max.max(c.transient);
                bin.cubes_before += (c.bond as f64).powi(3);
                bin.cubes_kept += c.cubes;
                bin.boxes_kept += c.boxes;
            }
            stats.add(one);
            ready.insert(prefix, tree);
        }
        remaining = (remaining - stats.error).max(0.0);
        let seconds = wave_begin.elapsed().as_secs_f64();
        let mut live = Vec::new();
        ready.values().for_each(|tree| visit(tree, &mut live));
        live_rows.push((live.len(), live.iter().map(parameters).sum::<usize>()));
        eprintln!(
            "height {height}: nodes {} boxes {} bond {} {seconds:.1} s",
            stats.nodes, stats.active, stats.max_bond
        );
        rows.push((height, stats, seconds));
    }
    let merge_seconds = begin.elapsed().as_secs_f64();

    let mut root = ready.remove(&Vec::new()).context("missing root")?;
    let begin = Instant::now();
    let (mut joins, mut join_error) = (0usize, 0.0f64);
    if coarsen {
        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);
        let mut node = Node {
            layout,
            sites: &sites,
            rule: last,
            budget: quadrature * norm,
            session: &mut session,
            stats: Stats::default(),
            error2: 0.0,
            joins: 0,
            join_error: 0.0,
            visited: 0,
            trial: (0, false, None),
            log: Vec::new(),
        };
        root = node.coarsen(root, &vec![(0, 0); layout.dims])?;
        (joins, join_error) = (node.joins, node.join_error);
    }
    let coarsen_seconds = begin.elapsed().as_secs_f64();
    let begin = Instant::now();
    let mut kept = Vec::new();
    visit(&root, &mut kept);
    let measured = overlap_error::measure(&kept, &patches, layout, &sites, lanes_count)?;
    let measure_seconds = begin.elapsed().as_secs_f64();
    drop(kept);
    let begin = Instant::now();
    let mut guaranteed = measured;
    if finish {
        ensure!(
            measured < allowance,
            "the merges already miss the tolerance"
        );
        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);
        let mut node = Node {
            layout,
            sites: &sites,
            rule: last,
            budget: allowance - measured,
            session: &mut session,
            stats: Stats::default(),
            error2: 0.0,
            joins: 0,
            join_error: 0.0,
            visited: 0,
            trial: (0, false, None),
            log: Vec::new(),
        };
        let (tree, _, error2, _) = node.finish(root, &vec![(0, 0); layout.dims])?;
        root = tree;
        guaranteed += error2.sqrt();
        joins = node.joins;
        eprintln!("finish looked at {} boxes", node.visited);
        ensure!(
            guaranteed <= allowance * (1.0 + 1e-2),
            "the last step missed its budget"
        );
    }
    let finish_seconds = begin.elapsed().as_secs_f64();
    let mut regions = Vec::new();
    collect(root, &mut regions);
    let final_params: usize = regions.iter().map(parameters).sum();
    let final_bond = regions.iter().map(Sub::max_bond_dim).max().unwrap_or(0);
    let final_regions = regions.len();
    let transform_rss = peak_rss_gib();
    // Three dense arrays no longer fit beyond 2^26 points; the measured error
    // still covers those runs.
    let (mut true_error, mut dense_error) = (None, None);
    if layout.sites() <= 26 {
        let output = dense_values(&PartitionedTreeTN::from_subdomains(regions)?, &sites, |s| {
            layout.weight_out(s)
        })?;
        let mut reference = dense_values(&state, &sites, |s| layout.weight_in(s))?;
        dft(&mut reference, layout);
        dense_error = Some(rel_l2(&output, &reference));
        drop(reference);
        let mut reference = grid();
        dft(&mut reference, layout);
        true_error = Some(rel_l2(&output, &reference));
    }
    let mut sum = Stats::default();
    for (_, stats, _) in &rows {
        sum.add(*stats);
    }
    println!(
        "{}",
        json!({
            "method": "C", "model": name, "bits": bits, "temperature": temperature, "eps": eps,
            "cap": cap, "lanes": lanes_count, "work_cap": work_rule, "resolved_cap": match work { Rule::Cap(cap) => Some(cap), _ => None }, "final_cap": final_rule,
            "policy": policy, "patches": patches.len(), "level0_image_bond": image_bond,
            "level0_application": std::env::var("LEVEL0").unwrap_or_else(|_| "fit".into()),
            "level0_seconds": level0_seconds, "merge_seconds": merge_seconds,
            "peak_rss_gib": transform_rss, "input_peak_rss_gib": input_rss,
            "input_seconds": input_seconds, "input_error": input_error,
            "patch_depths": patch_depths, "level0_raw": {"items": patches.len(),
                "max_bond": image_bond, "params": image_params, "bond_cube_sum": image_cubes},
            "root_bond_before_finish": rows[rows.len() - 1].1.max_bond,
            "peak_live_params": live_rows.iter().map(|l| l.1).max(), "absolute_tolerance": allowance,
            "application_error_bound": application_error,
            "error_bound": application_error + sum.error,
            "active_per_leaf": sum.active as f64 / patches.len() as f64,
            "max_bond": rows[..rows.len() - 1].iter().map(|r| r.1.max_bond).max(),
            "max_transient_bond": sum.transient, "params": sum.params, "bond_cube_sum": sum.cubes,
            "final": {"regions": final_regions, "max_bond": final_bond, "params": final_params},
            "rounds": rows.iter().zip(&live_rows).map(|((height, s, seconds), live)| json!({
                "live_boxes": live.0, "live_params": live.1,
                "height": height, "nodes": s.nodes, "active": s.active, "max_bond": s.max_bond,
                "transient": s.transient, "params": s.params, "bond_cube_sum": s.cubes,
                "splits": s.splits, "seconds": seconds, "node_seconds": s.node_seconds,
            })).collect::<Vec<_>>(),
            "width_products": bins.iter().map(|((height, eta), b)| json!({
                "height": height, "log2_eta": eta, "count": b.count, "pairs": b.pairs,
                "zero": b.zero, "probed": b.probed, "split": b.split, "bond_sum": b.bond_sum,
                "bond_max": b.bond_max, "transient_max": b.transient_max,
                "cubes_before": b.cubes_before, "cubes_kept": b.cubes_kept,
                "boxes_kept": b.boxes_kept,
            })).collect::<Vec<_>>(),
            "error_vs_true": true_error,
            "error_vs_input_dft": dense_error,
            "measured_error": measured / norm, "measure_seconds": measure_seconds,
            "finish_seconds": finish_seconds, "guaranteed_error": guaranteed / norm,
            "coarsen": coarsen, "joins": joins, "join_error": join_error,
            "coarsen_seconds": coarsen_seconds,
        })
    );
    Ok(())
}
