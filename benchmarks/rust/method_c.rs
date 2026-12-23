//! Prototype of per-term output partitions ("Method C", tensor4all-meta#194).
//!
//! The input patches form a binary tree over their site prefixes, so every merge
//! joins two true siblings. Each k term carries its own dyadic r partition: a
//! merge takes the common refinement of its children's partitions, and a box is
//! split only while its compressed bond exceeds the cap, on the axis whose two
//! children store fewer parameters. Level 0 is the library's isometric transform.
use std::{
    collections::{BTreeMap, BinaryHeap},
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    },
};

use tensor4all_partitionedtreetn::reconstruction::{
    take_truncation_times, truncate_toward_allowance_on_session,
};

use super::*;

type Sub = SubDomainTreeTN<usize>;
/// Per axis: number of fixed leading bits and their value (output bits in a
/// node's partition, input bits for a node of the merge tree).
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
    /// Disjoint dyadic boxes that cover the whole domain but need not come from
    /// a binary tree. Only ever the partition of a whole node.
    Flat(Vec<FlatBox>),
}

/// One box of a flat partition; no value where it is below its budget.
type FlatBox = (RBox, Option<Sub>);

/// A join along any axis that passed every test, waiting for its turn.
struct JoinOffer {
    /// Parameters it saves.
    saving: usize,
    /// Difference of the parent's fixed bits between the axes.
    skew: usize,
    parent: RBox,
    axis: usize,
    value: Option<Sub>,
    dev2: f64,
}

impl JoinOffer {
    /// Largest saving first, then the most compact parent; the box and axis
    /// make the order total.
    fn key(&self) -> impl Ord + '_ {
        use std::cmp::Reverse;
        (self.saving, Reverse((self.skew, &self.parent, self.axis)))
    }
}

impl PartialEq for JoinOffer {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}
impl Eq for JoinOffer {}
impl PartialOrd for JoinOffer {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for JoinOffer {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key().cmp(&other.key())
    }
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

/// Seconds spent compressing boxes, by step.
#[derive(Default, Clone, Copy)]
struct Clock {
    /// Boxes compressed.
    count: usize,
    /// Restricting the uncompressed box to a half.
    project: f64,
    /// Norm of the uncompressed box.
    norm: f64,
    /// Sweeps with SVD, and measuring what they lost.
    sweep: f64,
    check: f64,
    /// Sweeps run; more than `count` if some missed their budget.
    attempts: usize,
}

impl Clock {
    fn add(&mut self, other: Self) {
        self.count += other.count;
        self.project += other.project;
        self.norm += other.norm;
        self.sweep += other.sweep;
        self.check += other.check;
        self.attempts += other.attempts;
    }

    fn json(&self) -> Value {
        json!({"count": self.count, "project": self.project, "norm": self.norm,
            "sweep": self.sweep, "check": self.check, "attempts": self.attempts})
    }
}

/// Where the time of one merged box went, all its splits included.
#[derive(Default, Clone, Copy)]
struct BoxTimes {
    /// Adding the two children.
    add: f64,
    /// Compressing the sum.
    whole: Clock,
    /// Halves along the axes that were taken, and along those only tested.
    kept: Clock,
    tested: Clock,
}

/// Where the local joins of a node spent their time.
#[derive(Default, Clone, Copy)]
struct JoinTimes {
    add: f64,
    accepted: Clock,
    rejected: Clock,
}

#[derive(Default, Clone, Copy)]
struct Stats {
    nodes: usize,
    active: usize,
    max_bond: usize,
    transient: usize,
    params: usize,
    squares: f64,
    cubes: f64,
    splits: usize,
    error: f64,
    node_seconds: f64,
    /// Local joins tried and accepted after this node's merge.
    join_tries: usize,
    joins: usize,
    /// Accepted local joins by axis.
    axis_joins: [usize; 3],
    /// Boxes the children had joined, and how many of them this merge split
    /// again before its own joins.
    joined_before: usize,
    resplit: usize,
    /// Largest bond of the node's partition after its joins.
    kept_bond: usize,
    /// Guided boxes above the cap that the original k tree cannot split.
    over_cap: usize,
    over_cap_bond: usize,
    /// Restricting the children to common boxes.
    plan_seconds: f64,
    join_times: JoinTimes,
}

impl Stats {
    fn add(&mut self, other: Self) {
        self.nodes += other.nodes;
        self.active += other.active;
        self.max_bond = self.max_bond.max(other.max_bond);
        self.transient = self.transient.max(other.transient);
        self.params += other.params;
        self.squares += other.squares;
        self.cubes += other.cubes;
        self.splits += other.splits;
        self.error += other.error;
        self.node_seconds += other.node_seconds;
        self.join_tries += other.join_tries;
        self.joins += other.joins;
        (0..3).for_each(|a| self.axis_joins[a] += other.axis_joins[a]);
        self.joined_before += other.joined_before;
        self.resplit += other.resplit;
        self.kept_bond = self.kept_bond.max(other.kept_bond);
        self.over_cap += other.over_cap;
        self.over_cap_bond = self.over_cap_bond.max(other.over_cap_bond);
        self.plan_seconds += other.plan_seconds;
        self.join_times.add += other.join_times.add;
        self.join_times.accepted.add(other.join_times.accepted);
        self.join_times.rejected.add(other.join_times.rejected);
    }
}

struct Node<'a, 's> {
    layout: Layout,
    direction: Direction,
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
    /// Absolute L2 error the local joins of this node may add.
    join_budget: f64,
    /// Squared deviation the accepted local joins added, by disjoint boxes.
    join_dev2: f64,
    /// Boxes this node joined.
    joined: Vec<RBox>,
    /// The original k tree: the axis it splits each internal box on. With it,
    /// a box splits only there, so every partition is a cut of that tree.
    guide: Option<&'a BTreeMap<RBox, usize>>,
    /// Where two partitions split a box on different axes, refine on the last
    /// axis first instead of the first.
    last_axis_first: bool,
    /// Compressions since the last [`std::mem::take`], and the box under test.
    clock: Clock,
    times: BoxTimes,
}

impl<'a, 's> Node<'a, 's> {
    fn new(
        layout: Layout,
        direction: Direction,
        sites: &'a [DynIndex],
        rule: Rule,
        budget: f64,
        session: &'a mut Session<'s>,
    ) -> Self {
        Self {
            layout,
            direction,
            sites,
            rule,
            budget,
            session,
            stats: Stats::default(),
            error2: 0.0,
            joins: 0,
            join_error: 0.0,
            visited: 0,
            trial: (0, false, None),
            log: Vec::new(),
            join_budget: 0.0,
            join_dev2: 0.0,
            joined: Vec::new(),
            guide: None,
            last_axis_first: false,
            clock: Clock::default(),
            times: BoxTimes::default(),
        }
    }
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
    splits: usize,
    /// Seconds for the whole box, and where they went.
    seconds: f64,
    times: BoxTimes,
}

/// Totals of the candidates with the same height and width products.
#[derive(Default)]
struct Bin {
    count: usize,
    pairs: usize,
    zero: usize,
    probed: usize,
    split: [usize; 3],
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
                let site = self.direction.output_site(self.layout, axis, p);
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
        let norm = self.timed_norm(value)?;
        if norm <= budget {
            return Ok((None, norm));
        }
        let (candidate, residual) = self.timed_truncate(value, budget)?;
        Ok((Some(candidate), residual))
    }

    fn timed_norm(&mut self, value: &Sub) -> Result<f64> {
        let begin = Instant::now();
        let norm = value.norm_on_session(self.session)?;
        self.clock.count += 1;
        self.clock.norm += begin.elapsed().as_secs_f64();
        Ok(norm)
    }

    fn timed_truncate(&mut self, value: &Sub, budget: f64) -> Result<(Sub, f64)> {
        take_truncation_times();
        let done = truncate_toward_allowance_on_session(value, &0, budget, self.session)?;
        let times = take_truncation_times();
        self.clock.sweep += times.sweep;
        self.clock.check += times.check;
        self.clock.attempts += times.attempts;
        Ok(done)
    }

    /// Both halves of `source` along `axis`, compressed, and their total cost.
    fn halves(&mut self, source: &Sub, region: &RBox, axis: usize) -> Result<(f64, Vec<Half>)> {
        let mut total = 0.0;
        let mut halves: Vec<Half> = Vec::with_capacity(2);
        for side in 0..2 {
            let child = half(region, axis, side);
            let begin = Instant::now();
            let part = self.project(source, &child)?;
            self.clock.project += begin.elapsed().as_secs_f64();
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
    /// The last value is the input on `region` as it is carried upward, with
    /// the norm it may lack; absent where a join below did not pay. Unless `raw`
    /// is set (the default), a joined input is first reduced to the rank it needs at a small
    /// fraction of its box budget, so that the carried bond follows the function
    /// instead of adding up the bonds of every box below. What the reduction
    /// loses enters the error of the joined box by the triangle inequality, and
    /// losses of disjoint halves add in quadrature. With `raw` the input is the
    /// exact sum, as before, and loses nothing.
    fn finish(
        &mut self,
        tree: RTree,
        region: &RBox,
        raw: bool,
    ) -> Result<(RTree, f64, f64, Option<(Sub, f64)>)> {
        match tree {
            RTree::Flat(_) => Err(anyhow!("the last step needs a tree partition")),
            RTree::Leaf(None) => Ok((RTree::Leaf(None), 0.0, 0.0, None)),
            RTree::Leaf(Some(source)) => {
                let done = self.compress(&source, region)?;
                let (tree, cost, error2) =
                    self.deep(region, Some(source.clone()), 0.0, done, usize::MAX)?;
                Ok((tree, cost, error2, Some((source, 0.0))))
            }
            RTree::Split(axis, children) => {
                let [low, high] = *children;
                let empty = [&low, &high].map(|c| matches!(c, RTree::Leaf(None)));
                let low = self.finish(low, &half(region, axis, 0), raw)?;
                let high = self.finish(high, &half(region, axis, 1), raw)?;
                let (total, error2) = (low.1 + high.1, low.2 + high.2);
                let split = RTree::Split(axis, Box::new([low.0, high.0]));
                if (low.3.is_none() && !empty[0]) || (high.3.is_none() && !empty[1]) {
                    return Ok((split, total, error2, None));
                }
                let projector = self.projector(region)?;
                let mut joined: Option<Sub> = None;
                let mut lost2 = 0.0;
                for (part, lost) in [low.3, high.3].into_iter().flatten() {
                    lost2 += lost * lost;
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
                self.stats.transient = self.stats.transient.max(joined.max_bond_dim());
                let (carried, lost) = if raw {
                    (Some(joined), lost2.sqrt())
                } else {
                    let full = self.budget;
                    self.budget = full * REDUCE;
                    let reduced = self.compress(&joined, region);
                    self.budget = full;
                    let (reduced, reduction) = reduced?;
                    (reduced, lost2.sqrt() + reduction)
                };
                let Some(carried) = carried else {
                    return Ok((split, total, error2, None));
                };
                self.stats.max_bond = self.stats.max_bond.max(carried.max_bond_dim());
                let (value, residual) = self.compress(&carried, region)?;
                let own = value.as_ref().map_or(0.0, |v| self.rule.cost(v));
                if own <= total {
                    self.joins += 1;
                    let error = residual + lost;
                    return Ok((
                        RTree::Leaf(value),
                        own,
                        error * error,
                        Some((carried, lost)),
                    ));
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
                self.stats.squares += (bond as f64).powi(2);
                self.stats.cubes += (bond as f64).powi(3);
            }
            RTree::Split(_, children) => children.iter().for_each(|c| self.tally(c)),
            RTree::Flat(_) => unreachable!("a search inside one box returns a tree"),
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
        let (boxes, cubes, splits) = (self.stats.active, self.stats.cubes, self.stats.splits);
        let begin = Instant::now();
        self.trial = (0, false, None);
        let nonzero = source.is_some();
        let tree = self.refine(region, source, None, before)?;
        let (bond, probed, axis) = self.trial;
        let times = std::mem::take(&mut self.times);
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
                splits: self.stats.splits - splits,
                seconds: times.add + begin.elapsed().as_secs_f64(),
                times,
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
            None => {
                self.clock = Clock::default();
                let done = self.compress(&source, region)?;
                self.times.whole.add(std::mem::take(&mut self.clock));
                done
            }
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
                RTree::Leaf(_) | RTree::Flat(_) => None,
            };
            self.trial = (bond, levels > 0, axis);
            self.error2 += error2;
            self.tally(&tree);
            return Ok(tree);
        }
        let bond = value.as_ref().map_or(0, Sub::max_bond_dim);
        let axes: Vec<usize> = match self.guide {
            Some(guide) => guide.get(region).copied().into_iter().collect(),
            None => (0..region.len())
                .filter(|&a| region[a].0 < self.layout.bits)
                .collect(),
        };
        if let (Some(_), Rule::Cap(cap), true) = (self.guide, self.rule, axes.is_empty()) {
            if bond > cap {
                self.stats.over_cap += 1;
                self.stats.over_cap_bond = self.stats.over_cap_bond.max(bond);
            }
        }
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
                let mut kept = Clock::default();
                for axis in axes {
                    let (total, halves) = self.halves(&source, region, axis)?;
                    let mut clock = std::mem::take(&mut self.clock);
                    if total < best.as_ref().map_or(limit, |b| b.0) {
                        best = Some((total, axis, halves));
                        std::mem::swap(&mut kept, &mut clock);
                    }
                    self.times.tested.add(clock);
                }
                self.times.kept.add(kept);
            } else if let Some(value) = &value {
                let mut guess: Option<(f64, usize)> = None;
                for axis in axes {
                    let (total, _) = self.halves(value, region, axis)?;
                    if total < guess.map_or(limit, |g| g.0) {
                        guess = Some((total, axis));
                    }
                }
                self.times.tested.add(std::mem::take(&mut self.clock));
                if let Some((_, axis)) = guess {
                    let (total, halves) = self.halves(&source, region, axis)?;
                    self.times.kept.add(std::mem::take(&mut self.clock));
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
                self.stats.squares += (bond as f64).powi(2);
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
            RTree::Flat(_) => Err(anyhow!("a flat partition is merged by overlay")),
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
        if matches!(left, RTree::Flat(_)) || matches!(right, RTree::Flat(_)) {
            return self.overlay(left, right);
        }
        let axis = match (&left, &right) {
            (RTree::Leaf(_), RTree::Leaf(_)) => None,
            (RTree::Split(a, _), RTree::Leaf(_)) | (RTree::Leaf(_), RTree::Split(a, _)) => Some(*a),
            (RTree::Split(a, _), RTree::Split(b, _)) => Some(if self.last_axis_first {
                *a.max(b)
            } else {
                *a.min(b)
            }),
            _ => None,
        };
        if let Some(axis) = axis {
            let [l0, l1] = self.restrict(left, region, axis)?;
            let [r0, r1] = self.restrict(right, region, axis)?;
            let low = self.merge(&half(region, axis, 0), l0, r0)?;
            let high = self.merge(&half(region, axis, 1), l1, r1)?;
            return Ok(RTree::Split(axis, Box::new([low, high])));
        }
        let (RTree::Leaf(left), RTree::Leaf(right)) = (left, right) else {
            unreachable!("split and flat trees were handled above")
        };
        self.add_pair(region, left, right)
    }

    /// The common refinement of [`Self::merge`] without its sums: every box
    /// where two leaves meet becomes a task.
    fn plan(
        &mut self,
        region: &RBox,
        left: RTree,
        right: RTree,
        tasks: &mut Vec<Task>,
    ) -> Result<Plan> {
        let axis = match (&left, &right) {
            (RTree::Flat(_), _) | (_, RTree::Flat(_)) => {
                tasks.push(Task::Flat(left, right));
                return Ok(Plan::Task(tasks.len() - 1));
            }
            (RTree::Leaf(_), RTree::Leaf(_)) => None,
            (RTree::Split(a, _), RTree::Leaf(_)) | (RTree::Leaf(_), RTree::Split(a, _)) => Some(*a),
            (RTree::Split(a, _), RTree::Split(b, _)) => Some(if self.last_axis_first {
                *a.max(b)
            } else {
                *a.min(b)
            }),
        };
        if let Some(axis) = axis {
            let [l0, l1] = self.restrict(left, region, axis)?;
            let [r0, r1] = self.restrict(right, region, axis)?;
            let low = self.plan(&half(region, axis, 0), l0, r0, tasks)?;
            let high = self.plan(&half(region, axis, 1), l1, r1, tasks)?;
            return Ok(Plan::Split(axis, Box::new([low, high])));
        }
        let (RTree::Leaf(left), RTree::Leaf(right)) = (left, right) else {
            unreachable!("split and flat trees were handled above")
        };
        tasks.push(Task::Pair(region.clone(), left, right));
        Ok(Plan::Task(tasks.len() - 1))
    }

    /// Sum both children on one box, then compress and split it.
    fn add_pair(&mut self, region: &RBox, left: Option<Sub>, right: Option<Sub>) -> Result<RTree> {
        let before = left
            .as_ref()
            .map_or(0, parameters)
            .max(right.as_ref().map_or(0, parameters));
        let pair = left.is_some() && right.is_some();
        let begin = Instant::now();
        let sum = match (left, right) {
            (Some(left), Some(right)) => Some(left.add_on_session(&right, self.session)?),
            (one, other) => one.or(other),
        };
        if let Some(sum) = &sum {
            self.stats.transient = self.stats.transient.max(sum.max_bond_dim());
        }
        self.times.add = begin.elapsed().as_secs_f64();
        self.candidate(region, sum, pair, Some(before))
    }
}

impl Node<'_, '_> {
    /// Local joins after a node (tensor4all-meta#194, experiment 2): rejoin
    /// sibling leaves bottom-up where the joined box fits the cap, stores no
    /// more parameters than its halves and fits what is left of its join
    /// budget. Returns the partition and the squared deviation it added.
    ///
    /// A box may deviate by its volume share of [`Self::join_budget`]. A
    /// joined box inherits the deviation of its halves (in quadrature, as they
    /// are disjoint) and adds its own compression by the triangle inequality,
    /// so repeated joins on one path are charged too. Only the compressed
    /// parent is passed on.
    fn join_pass(&mut self, tree: RTree, region: &RBox) -> Result<(RTree, f64)> {
        let RTree::Split(axis, children) = tree else {
            return Ok((tree, 0.0));
        };
        let [low, high] = *children;
        let (low, low_dev2) = self.join_pass(low, &half(region, axis, 0))?;
        let (high, high_dev2) = self.join_pass(high, &half(region, axis, 1))?;
        let dev2 = low_dev2 + high_dev2;
        let (low, high) = match (low, high) {
            (RTree::Leaf(None), RTree::Leaf(None)) => return Ok((RTree::Leaf(None), dev2)),
            (RTree::Leaf(low), RTree::Leaf(high)) => (low, high),
            (low, high) => return Ok((RTree::Split(axis, Box::new([low, high])), dev2)),
        };
        match self.try_join(region, &low, &high, dev2)? {
            Some((value, dev2)) => {
                self.accept_join(region, axis);
                Ok((RTree::Leaf(value), dev2))
            }
            None => {
                let halves = [RTree::Leaf(low), RTree::Leaf(high)];
                Ok((RTree::Split(axis, Box::new(halves)), dev2))
            }
        }
    }

    fn accept_join(&mut self, region: &RBox, axis: usize) {
        self.joins += 1;
        if let Some(count) = self.stats.axis_joins.get_mut(axis) {
            *count += 1;
        }
        self.joined.push(region.clone());
    }

    /// The compressed sum of two halves of `region` and its squared deviation,
    /// if it passes the tests of [`Self::join_pass`]. `dev2` is what the halves
    /// already deviate.
    fn try_join(
        &mut self,
        region: &RBox,
        low: &Option<Sub>,
        high: &Option<Sub>,
        dev2: f64,
    ) -> Result<Option<(Option<Sub>, f64)>> {
        let bits: usize = region.iter().map(|r| r.0).sum();
        let allowance = self.join_budget * 0.5f64.powf(bits as f64 / 2.0) - dev2.sqrt();
        if allowance <= 0.0 {
            return Ok(None);
        }
        self.stats.join_tries += 1;
        let stored = low.as_ref().map_or(0, parameters) + high.as_ref().map_or(0, parameters);
        let begin = Instant::now();
        let projector = self.projector(region)?;
        let mut joined: Option<Sub> = None;
        for part in [low, high].into_iter().flatten() {
            let part = Sub::new_on_session(part.data().clone(), projector.clone(), self.session)?;
            joined = Some(match joined {
                Some(sum) => sum.add_on_session(&part, self.session)?,
                None => part,
            });
        }
        let joined = joined.context("one half holds a value")?;
        self.stats.join_times.add += begin.elapsed().as_secs_f64();
        self.clock = Clock::default();
        let norm = self.timed_norm(&joined)?;
        let (value, residual) = if norm <= allowance {
            (None, norm)
        } else {
            let (value, residual) = self.timed_truncate(&joined, allowance)?;
            (Some(value), residual)
        };
        let clock = std::mem::take(&mut self.clock);
        let bond = value.as_ref().map_or(0, Sub::max_bond_dim);
        let fits = match self.rule {
            Rule::Cap(cap) => bond <= cap,
            _ => true,
        };
        if fits && residual <= allowance && value.as_ref().map_or(0, parameters) <= stored {
            self.stats.join_times.accepted.add(clock);
            let dev = residual + dev2.sqrt();
            return Ok(Some((value, dev * dev)));
        }
        self.stats.join_times.rejected.add(clock);
        Ok(None)
    }

    /// Merge two partitions of the whole domain, at least one of them flat, on
    /// the pairwise intersections of their boxes.
    fn overlay(&mut self, left: RTree, right: RTree) -> Result<RTree> {
        let (left, right) = (self.flat(left), self.flat(right));
        let mut out = Vec::new();
        for (own, value) in &left {
            for (other, partner) in &right {
                let Some(region) = intersection(own, other) else {
                    continue;
                };
                let mut part = |value: &Option<Sub>, whole: &RBox| match value {
                    Some(value) if *whole != region => self.project(value, &region),
                    value => Ok(value.clone()),
                };
                let (low, high) = (part(value, own)?, part(partner, other)?);
                let tree = self.add_pair(&region, low, high)?;
                flatten(tree, &region, &mut out);
            }
        }
        Ok(RTree::Flat(out))
    }

    /// The boxes of a partition of the whole domain.
    fn flat(&self, tree: RTree) -> Vec<FlatBox> {
        let mut out = Vec::new();
        flatten(tree, &vec![(0, 0); self.layout.dims], &mut out);
        out
    }

    /// Local joins along any axis (tensor4all-meta#194): two boxes join if they
    /// are the halves of a dyadic box along either axis, whatever splits led to
    /// them. The tests are those of [`Self::join_pass`]. Among the joins that
    /// pass, the one that saves most parameters goes first; its parent may then
    /// join again.
    fn join_any(&mut self, tree: RTree) -> Result<(RTree, f64)> {
        let mut boxes: BTreeMap<RBox, (Option<Sub>, f64)> = self
            .flat(tree)
            .into_iter()
            .map(|(region, value)| (region, (value, 0.0)))
            .collect();
        let mut offers = BinaryHeap::new();
        for region in boxes.keys() {
            // Each pair once, from its lower half.
            for axis in 0..region.len() {
                if region[axis].0 > 0 && region[axis].1 % 2 == 0 {
                    offers.extend(self.offer(&boxes, region, axis)?);
                }
            }
        }
        while let Some(offer) = offers.pop() {
            let halves = [0, 1].map(|side| half(&offer.parent, offer.axis, side));
            // A box that joined is gone for good: only larger boxes appear.
            if !halves.iter().all(|h| boxes.contains_key(h)) {
                continue;
            }
            let mut empty = true;
            for h in &halves {
                empty &= boxes.remove(h).is_some_and(|b| b.0.is_none());
            }
            if !empty {
                self.accept_join(&offer.parent, offer.axis);
            }
            boxes.insert(offer.parent.clone(), (offer.value, offer.dev2));
            for axis in 0..offer.parent.len() {
                if offer.parent[axis].0 > 0 {
                    offers.extend(self.offer(&boxes, &offer.parent, axis)?);
                }
            }
        }
        let volume: f64 = boxes
            .keys()
            .map(|b| 0.5f64.powi(b.iter().map(|r| r.0 as i32).sum()))
            .sum();
        ensure!(volume == 1.0, "the joined boxes do not cover the domain");
        let dev2 = boxes.values().map(|b| b.1).sum();
        let boxes = boxes.into_iter().map(|(r, (value, _))| (r, value));
        Ok((RTree::Flat(boxes.collect()), dev2))
    }

    /// The join of `region` with its partner along `axis`, if the partner is a
    /// box of the partition and the join passes.
    fn offer(
        &mut self,
        boxes: &BTreeMap<RBox, (Option<Sub>, f64)>,
        region: &RBox,
        axis: usize,
    ) -> Result<Option<JoinOffer>> {
        let mut parent = region.clone();
        parent[axis] = (region[axis].0 - 1, region[axis].1 / 2);
        let [low, high] = [0, 1].map(|side| boxes.get(&half(&parent, axis, side)));
        let (Some((low, low_dev2)), Some((high, high_dev2))) = (low, high) else {
            return Ok(None);
        };
        let dev2 = low_dev2 + high_dev2;
        let joined = if low.is_none() && high.is_none() {
            Some((None, dev2))
        } else {
            self.try_join(&parent, low, high, dev2)?
        };
        let count = |value: &Option<Sub>| value.as_ref().map_or(0, parameters);
        Ok(joined.map(|(value, dev2)| JoinOffer {
            saving: count(low) + count(high) - count(&value),
            skew: parent[0].0.abs_diff(parent[parent.len() - 1].0),
            parent,
            axis,
            value,
            dev2,
        }))
    }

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

/// The box two dyadic boxes share.
fn intersection(a: &RBox, b: &RBox) -> Option<RBox> {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| {
            let (coarse, fine) = if a.0 <= b.0 { (a, b) } else { (b, a) };
            (fine.1 >> (fine.0 - coarse.0) == coarse.1).then_some(fine)
        })
        .collect()
}

/// Append the boxes of `tree`, a partition of `region`.
fn flatten(tree: RTree, region: &RBox, out: &mut Vec<FlatBox>) {
    match tree {
        RTree::Leaf(value) => out.push((region.clone(), value)),
        RTree::Split(axis, children) => {
            for (side, child) in (*children).into_iter().enumerate() {
                flatten(child, &half(region, axis, side), out);
            }
        }
        RTree::Flat(boxes) => out.extend(boxes),
    }
}

/// Whether one leaf of `tree` (on `region`) covers all of `target`, that is,
/// whether the partition is not split inside `target`.
fn leaf_covers(tree: &RTree, region: &RBox, target: &RBox) -> bool {
    match tree {
        RTree::Flat(boxes) => boxes
            .iter()
            .any(|(own, _)| intersection(own, target).as_ref() == Some(target)),
        RTree::Leaf(_) => true,
        RTree::Split(axis, children) => {
            let (depth, value) = target[*axis];
            let at = region[*axis].0;
            if depth <= at {
                return false;
            }
            let side = (value >> (depth - at - 1)) & 1;
            leaf_covers(&children[side], &half(region, *axis, side), target)
        }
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
        RTree::Flat(boxes) => out.extend(boxes.iter().filter_map(|b| b.1.clone())),
    }
}

enum Source {
    Image(Sub),
    Pair(RTree, RTree),
}

struct Job {
    prefix: Vec<usize>,
    source: Source,
    /// Boxes the children joined, to count how many this merge splits again.
    joined: Vec<RBox>,
}

/// Which way a transform goes.
///
/// Along the axis sites it is given, the library transform reads its input
/// most significant bit first and writes its output least significant bit
/// first. The forward transform is given each axis in site order, so k is
/// natural and r reversed. The inverse is given the same sites in reverse, so it
/// reads the forward output as it is stored and writes k back in natural order.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Direction {
    Forward,
    Inverse,
}

impl Direction {
    /// Site of input bit `p` (most significant first) of `axis`.
    fn input_site(self, layout: Layout, axis: usize, p: usize) -> usize {
        let level = match self {
            Self::Forward => p,
            Self::Inverse => layout.bits - 1 - p,
        };
        level * layout.dims + axis
    }

    /// Site of output bit `p` (most significant first) of `axis`.
    fn output_site(self, layout: Layout, axis: usize, p: usize) -> usize {
        let level = match self {
            Self::Forward => layout.bits - 1 - p,
            Self::Inverse => p,
        };
        level * layout.dims + axis
    }

    fn options(self) -> FourierOptions {
        super::loosened(match self {
            Self::Forward => FourierOptions::forward(),
            Self::Inverse => FourierOptions::inverse(),
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::Inverse => "inverse",
        }
    }
}

/// One input patch of a transform: the (axis, side) of every split on the way
/// to it in the merge tree, and its value.
pub(super) struct Leaf {
    splits: Vec<(usize, usize)>,
    value: Sub,
}

impl Leaf {
    fn path(&self) -> Vec<usize> {
        self.splits.iter().map(|s| s.1).collect()
    }
}

/// The leaves of a partition, with the splits that lead to them.
fn leaves_of(tree: RTree, splits: &mut Vec<(usize, usize)>, out: &mut Vec<Leaf>) {
    match tree {
        RTree::Leaf(None) => {}
        RTree::Leaf(Some(value)) => out.push(Leaf {
            splits: splits.clone(),
            value,
        }),
        // No tree led to these boxes: name each by its fixed bits, axis by axis.
        RTree::Flat(boxes) => {
            for (region, value) in boxes {
                let Some(value) = value else { continue };
                let mut splits = splits.clone();
                for (axis, &(depth, bits)) in region.iter().enumerate() {
                    splits.extend((0..depth).rev().map(|p| (axis, (bits >> p) & 1)));
                }
                out.push(Leaf { splits, value });
            }
        }
        RTree::Split(axis, children) => {
            for (side, child) in (*children).into_iter().enumerate() {
                splits.push((axis, side));
                leaves_of(child, splits, out);
                splits.pop();
            }
        }
    }
}

/// The box a projector fixes, where bit `p` of `axis` sits at `site(axis, p)`.
fn fixed_box(
    projector: &Projector,
    sites: &[DynIndex],
    layout: Layout,
    site: impl Fn(usize, usize) -> usize,
) -> RBox {
    (0..layout.dims)
        .map(|axis| {
            let (mut depth, mut value) = (0, 0);
            while depth < layout.bits {
                let Some(bit) = projector.get(&sites[site(axis, depth)]) else {
                    break;
                };
                value = 2 * value + bit;
                depth += 1;
            }
            (depth, value)
        })
        .collect()
}

/// Settings shared by both directions.
#[derive(Clone)]
struct Settings {
    layout: Layout,
    eps: f64,
    lanes: usize,
    work: Rule,
    work_name: String,
    last: Rule,
    last_name: String,
    policy: String,
    /// Certified power, or `None` for the quadrature budget.
    power: Option<f64>,
    coarsen: bool,
    finish: bool,
    /// Local joins after every node (tensor4all-meta#194, experiment 2).
    join: bool,
    /// Share of each node budget kept for local joins; the merges get the
    /// rest. Set it alike in runs that compare joins on and off.
    join_share: f64,
    /// Split only along the original k tree.
    guided: bool,
    /// Local joins along any axis instead of between tree siblings only.
    any_axis: bool,
    /// Keep every partition as a plain set of boxes, joins or not.
    flat: bool,
    /// See [`Node::last_axis_first`].
    last_axis_first: bool,
    /// How the merges split the budget over the nodes, with the absolute error
    /// of the input; `None` keeps the policy.
    budget: Option<(NodeBudget, f64)>,
    /// Give each of the N Level 0 terms a share 1/√N of the Level 0 allowance
    /// instead of 1/N, and add their errors in quadrature.
    level0_quadrature: bool,
    /// Give each Level 0 term this multiple of its merge-tree node budget and
    /// add the errors in quadrature.
    level0_factor: Option<f64>,
    /// Never split a Level 0 image; the cap applies to merged boxes only.
    whole_level0: bool,
    /// Split the result once more, down to this bond; see [`final_split`].
    final_split: Option<usize>,
}

impl Settings {
    fn parse(
        layout: Layout,
        eps: f64,
        lanes: usize,
        work_rule: &str,
        final_rule: &str,
        policy: &str,
    ) -> Result<Self> {
        // A trailing "+d" rejoins r boxes of the final result.
        // "+f" instead measures the error before the last compression, which then
        // gets everything that is left of the allowance.
        let (policy, coarsen, finish) = match (policy.strip_suffix("+d"), policy.strip_suffix("+f"))
        {
            (Some(base), _) => (base, true, false),
            (_, Some(base)) => (base, false, true),
            _ => (policy, false, false),
        };
        // Certified policies split the allowance over the rounds in proportion to
        // S_h^p, where S_h sums the node norms |F_K| of round h, and inside a round
        // in proportion to |F_K|. Node errors then add to at most the allowance by
        // the triangle inequality, and what a round does not spend passes to later
        // rounds.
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
        Ok(Self {
            layout,
            eps,
            lanes,
            work: Rule::parse(work_rule)?,
            work_name: work_rule.into(),
            last: Rule::parse(final_rule)?,
            last_name: final_rule.into(),
            policy: policy.into(),
            power,
            coarsen,
            finish,
            join: false,
            join_share: 0.0,
            guided: false,
            any_axis: false,
            flat: false,
            last_axis_first: false,
            budget: None,
            level0_quadrature: false,
            level0_factor: None,
            whole_level0: false,
            final_split: None,
        })
    }

    fn with_work(&self, work_rule: &str) -> Result<Self> {
        Ok(Self {
            work: Rule::parse(work_rule)?,
            work_name: work_rule.into(),
            ..self.clone()
        })
    }

    /// Settings for an inverse with `rule`. A plain rule skips the last step and
    /// keeps the work rule through the root (tensor4all-meta#194); `RULE+f`
    /// runs the last step as the forward does.
    ///
    /// Further suffixes, in any order: `+j` joins locally after every node,
    /// `+a` joins along any axis instead of between tree siblings only, `+y`
    /// refines on the last axis first where two partitions disagree, `+o` keeps
    /// the partitions as plain sets of boxes without joining (a check of `+a`),
    /// `+g` splits only along the original k tree, `+bSHARE` puts a floor under
    /// the node budgets ([`NodeBudget::Floor`]) from `input_error`, the absolute
    /// error of the r input, `+n` divides the Level 0 allowance by √N instead of
    /// N, `+lF` gives every Level 0 term F times its node budget, `+u` keeps every Level 0 image in one box, `+sCAP` splits the final result once more, down to bond CAP.
    /// `JOIN_SHARE` (default 0)
    /// is the share of every node budget kept for joins, with or without `+j`.
    fn inverse(&self, rule: &str, input_error: f64) -> Result<Self> {
        if let Some(rule) = rule.strip_suffix("+f") {
            return self.with_work(rule);
        }
        let mut parts = rule.split('+');
        let base = parts.next().context("empty inverse rule")?;
        let mut settings = self.with_work(base)?;
        for flag in parts {
            match flag {
                "j" => settings.join = true,
                "a" => (settings.join, settings.any_axis, settings.flat) = (true, true, true),
                "o" => settings.flat = true,
                "y" => settings.last_axis_first = true,
                "g" => settings.guided = true,
                "n" => settings.level0_quadrature = true,
                "u" => settings.whole_level0 = true,
                other if other.starts_with('l') => {
                    settings.level0_factor = Some(other[1..].parse()?);
                }
                other if other.starts_with('s') => {
                    settings.final_split = Some(other[1..].parse()?);
                }
                other => {
                    let share = other.strip_prefix('b').with_context(|| {
                        format!(
                            "unknown inverse flag +{other}; use +j, +a, +y, +o, +g, +n, +lF, +u, +bSHARE, +sCAP or +f"
                        )
                    })?;
                    ensure!(self.power.is_none(), "+b needs the policy quad");
                    settings.budget = Some((NodeBudget::floor(share)?, input_error));
                }
            }
        }
        settings.work_name = rule.into();
        settings.join_share = match std::env::var("JOIN_SHARE") {
            Ok(share) => share.parse()?,
            Err(_) => 0.0,
        };
        ensure!(
            (0.0..1.0).contains(&settings.join_share),
            "JOIN_SHARE must lie in [0, 1)"
        );
        ensure!(
            !settings.join || settings.join_share > 0.0,
            "+j and +a need a positive JOIN_SHARE"
        );
        settings.last = settings.work;
        settings.last_name = rule.into();
        settings.finish = false;
        settings.coarsen = false;
        Ok(settings)
    }
}

/// Bond histogram of a set of terms.
fn bond_histogram<'a>(terms: impl Iterator<Item = &'a Sub>) -> BTreeMap<usize, usize> {
    let mut bonds = BTreeMap::new();
    for term in terms {
        *bonds.entry(term.max_bond_dim()).or_default() += 1;
    }
    bonds
}

/// The input of a transform, its merge tree and its Level 0 images.
struct Prepared {
    begin_all: Instant,
    /// |F_K|^2, height and input box of every merge-tree node.
    weights: BTreeMap<Vec<usize>, f64>,
    heights: BTreeMap<Vec<usize>, usize>,
    node_boxes: BTreeMap<Vec<usize>, RBox>,
    rounds: usize,
    leaf_depths: BTreeMap<String, usize>,
    input_params: usize,
    input_bond: usize,
    level0_seconds: f64,
    allowance: f64,
    application_error: f64,
    norm: f64,
    /// The Level 0 image of every input leaf, by its path.
    images: BTreeMap<Vec<usize>, Sub>,
    image_bond: usize,
    image_params: usize,
    image_cubes: f64,
    image_bonds: BTreeMap<usize, usize>,
}

/// Restart the peak RSS, index the merge tree of `leaves` and run Level 0.
fn level_zero(
    direction: Direction,
    sites: &[DynIndex],
    leaves: &[Leaf],
    settings: &Settings,
) -> Result<Prepared> {
    let layout = settings.layout;
    let lanes_count = settings.lanes;
    // Restart the peak, so that it describes this transform only.
    std::fs::write("/proc/self/clear_refs", "5")?;
    let begin_all = Instant::now();
    let state =
        PartitionedTreeTN::from_subdomains(leaves.iter().map(|l| l.value.clone()).collect())?;

    // |F_K|^2 of every tree node. The transform is unitary and input patches are
    // orthogonal, so a node's norm is the norm of the input below it.
    let root_box: RBox = vec![(0, 0); layout.dims];
    let input_site = |axis, p| direction.input_site(layout, axis, p);
    let mut weights = BTreeMap::<Vec<usize>, f64>::new();
    let mut heights = BTreeMap::<Vec<usize>, usize>::new();
    let mut node_boxes = BTreeMap::<Vec<usize>, RBox>::new();
    let mut paths = BTreeMap::<RBox, Vec<usize>>::new();
    for leaf in leaves {
        let weight = leaf.value.norm()?.powi(2);
        let path = leaf.path();
        let mut region = root_box.clone();
        for depth in 0..=path.len() {
            if depth > 0 {
                let (axis, side) = leaf.splits[depth - 1];
                region = half(&region, axis, side);
            }
            let node = path[..depth].to_vec();
            *weights.entry(node.clone()).or_default() += weight;
            let height = heights.entry(node.clone()).or_default();
            *height = (*height).max(path.len() - depth);
            node_boxes.insert(node, region.clone());
        }
        ensure!(
            fixed_box(leaf.value.projector(), sites, layout, input_site) == region,
            "a leaf's projector does not match its path"
        );
        paths.insert(region, path);
    }
    let rounds = heights[&Vec::new()] + 1;
    let mut leaf_depths = BTreeMap::<String, usize>::new();
    for leaf in leaves {
        *leaf_depths
            .entry(format!("{:02}", leaf.splits.len()))
            .or_default() += 1;
    }
    let input_params: usize = leaves.iter().map(|l| parameters(&l.value)).sum();
    let input_bond = leaves
        .iter()
        .map(|l| l.value.max_bond_dim())
        .max()
        .unwrap_or(0);
    let axes: Vec<Vec<DynIndex>> = (0..layout.dims)
        .map(|axis| {
            (0..layout.bits)
                .map(|p| sites[input_site(axis, p)].clone())
                .collect()
        })
        .collect();

    let mut lanes = TenferroLanes::new((0..lanes_count).map(|_| CpuEngine::serial()).collect())?;
    let begin = Instant::now();
    let norm = weights[&Vec::new()].sqrt();
    let mut images = BTreeMap::<Vec<usize>, Sub>::new();
    let mut place = |input: &Projector, term: &Sub| -> Result<()> {
        let region = fixed_box(input, sites, layout, input_site);
        let path = paths
            .get(&region)
            .context("a Level 0 image of no input patch")?;
        ensure!(
            images.insert(path.clone(), term.clone()).is_none(),
            "two Level 0 images of one input patch"
        );
        Ok(())
    };
    // The forward output omits r boxes that fell below their budget; they are
    // zero.
    let coverage = match direction {
        Direction::Forward => CoverageContract::Complete,
        Direction::Inverse => CoverageContract::ZeroForMissingLeaves,
    };
    let (allowance, application_error) = if let Some(factor) = settings.level0_factor {
        let (split, error) = settings.budget.context("+l needs +b")?;
        let allowance = settings.eps * norm;
        // Node budgets are proportional to what Level 0 leaves of the
        // allowance A: b = (A - e) s, with e² = Σ (F b)² over the terms.
        let unit = 1.0 / (norm * (rounds as f64).sqrt());
        let (shape, _) = split.split(&weights, &node_boxes, unit, error)?;
        let own: Vec<f64> = leaves.iter().map(|l| factor * shape[&l.path()]).collect();
        let total = own.iter().map(|b| b * b).sum::<f64>().sqrt();
        let left = allowance / (1.0 + total);
        let jobs: Vec<(&Leaf, f64)> = leaves.iter().zip(own.iter().map(|b| b * left)).collect();
        let done = on_lanes(lanes_count, jobs, |(leaf, budget), _| {
            let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()])?;
            let state = PartitionedTreeTN::from_subdomain(leaf.value.clone())?;
            // The library spends LEAF_SHARE of the tolerance on Level 0.
            let rtol = (budget / (LEAF_SHARE * leaf.value.norm()?)).min(0.5);
            transform(
                &mut lanes,
                &state,
                &axes,
                rtol,
                1,
                Some(0),
                direction.options(),
                coverage,
            )
        })?;
        let mut error2 = 0.0;
        for level0 in &done {
            error2 += level0.report().error_bound.powi(2);
            for (input, _, term) in level0.items() {
                place(input, term)?;
            }
        }
        (allowance, error2.sqrt())
    } else {
        // The library divides its Level 0 allowance by the number of terms. A
        // tolerance larger by √N turns that into 1/√N of the true allowance.
        let widen = if settings.level0_quadrature {
            (leaves.len() as f64).sqrt()
        } else {
            1.0
        };
        let level0 = transform(
            &mut lanes,
            &state,
            &axes,
            settings.eps * widen,
            lanes_count,
            Some(0),
            direction.options(),
            coverage,
        )?;
        let allowance = level0.report().absolute_tolerance / widen;
        let sum = level0.report().error_bound;
        for (input, _, term) in level0.items() {
            place(input, term)?;
        }
        if settings.level0_quadrature {
            // Every term error is at most `each`, so Σe² <= each · Σe.
            let each = LEAF_SHARE * allowance / widen;
            (allowance, (each * sum).sqrt())
        } else {
            (allowance, sum)
        }
    };
    let level0_seconds = begin.elapsed().as_secs_f64();
    ensure!(images.len() == leaves.len(), "an input patch without image");
    let image_bond = images.values().map(Sub::max_bond_dim).max().unwrap_or(0);
    let image_params: usize = images.values().map(parameters).sum();
    let image_cubes: f64 = images
        .values()
        .map(|v| (v.max_bond_dim() as f64).powi(3))
        .sum();
    let image_bonds = bond_histogram(images.values());
    eprintln!(
        "{} level 0 done: {} patches, raw bond {image_bond}, {level0_seconds:.1} s",
        direction.name(),
        leaves.len()
    );

    Ok(Prepared {
        begin_all,
        weights,
        heights,
        node_boxes,
        rounds,
        leaf_depths,
        input_params,
        input_bond,
        level0_seconds,
        allowance,
        application_error,
        norm,
        images,
        image_bond,
        image_params,
        image_cubes,
        image_bonds,
    })
}

/// One independent piece of an r node.
enum Task {
    Image(Sub),
    Pair(RBox, Option<Sub>, Option<Sub>),
    /// Partitions without a tree, merged as a whole.
    Flat(RTree, RTree),
}

/// The common refinement of an r node; a leaf names its task.
enum Plan {
    Task(usize),
    Split(usize, Box<[Plan; 2]>),
}

impl Plan {
    fn assemble(self, parts: &mut [Option<RTree>]) -> Result<RTree> {
        Ok(match self {
            Self::Task(index) => parts[index].take().context("a task without result")?,
            Self::Split(axis, children) => {
                let [low, high] = *children;
                let low = low.assemble(parts)?;
                RTree::Split(axis, Box::new([low, high.assemble(parts)?]))
            }
        })
    }
}

/// Run `work` on every job, each lane taking the next free one. Results keep
/// the order of the jobs.
fn on_lanes<J: Send, R: Send>(
    lanes: usize,
    jobs: Vec<J>,
    work: impl Fn(J, &mut Session) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let slots: Vec<Mutex<Option<J>>> = jobs.into_iter().map(|j| Mutex::new(Some(j))).collect();
    let next = AtomicUsize::new(0);
    let mut all = std::thread::scope(|scope| -> Result<Vec<(usize, R)>> {
        let workers: Vec<_> = (0..lanes.min(slots.len()))
            .map(|_| {
                scope.spawn(|| -> Result<Vec<(usize, R)>> {
                    let mut engine = CpuEngine::serial();
                    let mut session = Session::new(&mut engine);
                    let mut done = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(slot) = slots.get(index) else {
                            return Ok(done);
                        };
                        let job = slot
                            .lock()
                            .map_err(|_| anyhow!("a worker panicked"))?
                            .take()
                            .context("job taken twice")?;
                        done.push((index, work(job, &mut session)?));
                    }
                })
            })
            .collect();
        let mut all = Vec::new();
        for worker in workers {
            all.extend(worker.join().map_err(|_| anyhow!("a worker panicked"))??);
        }
        Ok(all)
    })?;
    all.sort_by_key(|(index, _)| *index);
    Ok(all.into_iter().map(|(_, result)| result).collect())
}

/// Transform `leaves` with per-term output partitions, merging along the tree
/// their splits describe. Returns the final output partition and a report.
fn transform_tree(
    direction: Direction,
    sites: &[DynIndex],
    leaves: &[Leaf],
    settings: &Settings,
    guide: Option<&BTreeMap<RBox, usize>>,
    onto: Option<&[Leaf]>,
) -> Result<(Vec<Leaf>, Value, Option<Onto>)> {
    let layout = settings.layout;
    let lanes_count = settings.lanes;
    let (last, finish) = (settings.last, settings.finish);
    let mut work = settings.work;
    let Prepared {
        begin_all,
        weights,
        heights,
        node_boxes,
        rounds,
        leaf_depths,
        input_params,
        input_bond,
        level0_seconds,
        allowance,
        application_error,
        norm,
        mut images,
        image_bond,
        image_params,
        image_cubes,
        image_bonds,
    } = level_zero(direction, sites, leaves, settings)?;
    let root_box: RBox = vec![(0, 0); layout.dims];
    let mut remaining = allowance - application_error;
    let mut round_norms = vec![0.0f64; rounds];
    for (node, height) in &heights {
        round_norms[*height] += weights[node].sqrt();
    }
    let quadrature = remaining / (norm * (rounds as f64).sqrt());
    let split = match settings.budget {
        Some((budget, error)) => Some(budget.split(&weights, &node_boxes, quadrature, error)?),
        None => None,
    };
    let (node_budgets, budget_report) = split.unzip();
    let mut ready: BTreeMap<Vec<usize>, RTree> = BTreeMap::new();
    let mut joined_boxes: BTreeMap<Vec<usize>, Vec<RBox>> = BTreeMap::new();
    let mut waves: Vec<Vec<Vec<usize>>> = vec![Vec::new(); rounds];
    for (node, height) in &heights {
        waves[*height].push(node.clone());
    }

    let begin = Instant::now();
    let mut rows = Vec::new();
    let mut live_rows: Vec<(usize, usize)> = Vec::new();
    let mut bins: BTreeMap<(usize, Vec<i64>), Bin> = BTreeMap::new();
    let mut box_times = Vec::new();
    for (height, wave) in waves.into_iter().enumerate() {
        let wave_begin = Instant::now();
        let scale = match settings.power {
            Some(p) => {
                let left: f64 = round_norms[height..].iter().map(|n| n.powf(p)).sum();
                remaining * round_norms[height].powf(p) / left / round_norms[height]
            }
            None => quadrature,
        };
        let mut jobs = Vec::with_capacity(wave.len());
        for prefix in wave {
            let mut joined = Vec::new();
            for bit in 0..2 {
                let mut child = prefix.clone();
                child.push(bit);
                joined.extend(joined_boxes.remove(&child).unwrap_or_default());
            }
            let source = if let Some(image) = images.remove(&prefix) {
                Source::Image(image)
            } else {
                // A child that no leaf lies under is zero.
                let mut take = |bit| -> Result<RTree> {
                    let mut child = prefix.clone();
                    child.push(bit);
                    if heights.contains_key(&child) {
                        ready.remove(&child).context("missing sibling")
                    } else {
                        Ok(RTree::Leaf(None))
                    }
                };
                Source::Pair(take(0)?, take(1)?)
            };
            jobs.push(Job {
                prefix,
                source,
                joined,
            });
        }
        let root: RBox = vec![(0, 0); layout.dims];
        let node_for = |prefix: &Vec<usize>| {
            let rule = if height == 0 && settings.whole_level0 {
                Rule::Cap(usize::MAX)
            } else if prefix.is_empty() && !finish {
                last
            } else {
                work
            };
            let budget = match &node_budgets {
                Some(budgets) => budgets[prefix],
                None => scale * weights[prefix].sqrt(),
            };
            (rule, budget)
        };
        // Merges and local joins split the node budget, and their errors add by
        // the triangle inequality.
        let share = settings.join_share;
        // 1. Refine both children of every r node to common boxes.
        let planned = on_lanes(lanes_count, jobs, |job: Job, session| {
            let start = Instant::now();
            let (rule, budget) = node_for(&job.prefix);
            let mut tasks = Vec::new();
            let plan = match job.source {
                Source::Image(image) => {
                    tasks.push(Task::Image(image));
                    Plan::Task(0)
                }
                Source::Pair(a, b) => {
                    let mut node = Node::new(layout, direction, sites, rule, budget, session);
                    node.last_axis_first = settings.last_axis_first;
                    node.plan(&root, a, b, &mut tasks)?
                }
            };
            let seconds = start.elapsed().as_secs_f64();
            Ok((job.prefix, job.joined, plan, tasks, seconds))
        })?;
        let mut nodes = Vec::with_capacity(planned.len());
        let mut tasks = Vec::new();
        for (index, (prefix, joined, plan, own, seconds)) in planned.into_iter().enumerate() {
            let first = tasks.len();
            tasks.extend(own.into_iter().map(|task| (index, task)));
            nodes.push((prefix, joined, plan, first..tasks.len(), seconds));
        }
        // 2. Add, compress and split every (r node, k box) on its own.
        let done = on_lanes(
            lanes_count,
            tasks,
            |(index, task): (usize, Task), session| {
                let start = Instant::now();
                let (rule, budget) = node_for(&nodes[index].0);
                let budget = budget * (1.0 - share);
                let mut node = Node::new(layout, direction, sites, rule, budget, session);
                node.guide = guide;
                node.last_axis_first = settings.last_axis_first;
                let tree = match task {
                    Task::Image(image) => node.candidate(&root, Some(image), false, None)?,
                    Task::Pair(region, a, b) => node.add_pair(&region, a, b)?,
                    Task::Flat(a, b) => node.merge(&root, a, b)?,
                };
                node.stats.node_seconds = start.elapsed().as_secs_f64();
                Ok((tree, node.stats, node.error2, node.log, node.visited))
            },
        )?;
        // 3. Put the boxes of every r node together and join them.
        let mut done = done.into_iter();
        let jobs: Vec<_> = nodes
            .into_iter()
            .map(|(prefix, joined, plan, range, seconds)| {
                let own: Vec<_> = done.by_ref().take(range.len()).collect();
                (prefix, joined, plan, own, seconds)
            })
            .collect();
        let results = on_lanes(
            lanes_count,
            jobs,
            |(prefix, joined, plan, own, seconds), session| {
                let start = Instant::now();
                let (rule, budget) = node_for(&prefix);
                let mut node = Node::new(
                    layout,
                    direction,
                    sites,
                    rule,
                    budget * (1.0 - share),
                    session,
                );
                node.join_budget = budget * share;
                node.guide = guide;
                node.last_axis_first = settings.last_axis_first;
                let mut parts = Vec::with_capacity(own.len());
                for (tree, stats, error2, log, visited) in own {
                    parts.push(Some(tree));
                    node.stats.add(stats);
                    node.error2 += error2;
                    node.log.extend(log);
                    node.visited += visited;
                }
                let mut tree = plan.assemble(&mut parts)?;
                node.stats.joined_before = joined.len();
                node.stats.resplit = joined
                    .iter()
                    .filter(|target| !leaf_covers(&tree, &root, target))
                    .count();
                if settings.flat {
                    tree = RTree::Flat(node.flat(tree));
                }
                if settings.join {
                    let (joined_tree, dev2) = if settings.any_axis {
                        node.join_any(tree)?
                    } else {
                        node.join_pass(tree, &root)?
                    };
                    tree = joined_tree;
                    node.join_dev2 = dev2;
                }
                if node.visited > 0 && prefix.is_empty() {
                    eprintln!("deep search looked at {} boxes", node.visited);
                }
                let mut kept = Vec::new();
                visit(&tree, &mut kept);
                node.stats.kept_bond = kept.iter().map(Sub::max_bond_dim).max().unwrap_or(0);
                node.stats.nodes = 1;
                node.stats.error = node.error2.sqrt() + node.join_dev2.sqrt();
                node.stats.joins = node.joins;
                node.stats.plan_seconds = seconds;
                node.stats.node_seconds += seconds + start.elapsed().as_secs_f64();
                let joined = std::mem::take(&mut node.joined);
                Ok((prefix, tree, node.stats, node.log, joined))
            },
        )?;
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
        for (prefix, tree, one, log, joined) in results {
            joined_boxes.insert(prefix.clone(), joined);
            // Widths multiply to 2^(2 bits - fixed input bits - fixed output
            // bits), over N.
            let free: Vec<i64> = node_boxes[&prefix]
                .iter()
                .map(|&(fixed, _)| (layout.bits - fixed) as i64)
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
                box_times.push(json!({
                    "height": height, "fixed": c.fixed, "pair": c.pair,
                    "transient": c.transient, "bond": c.bond, "splits": c.splits,
                    "boxes": c.boxes, "seconds": c.seconds, "add": c.times.add,
                    "whole": c.times.whole.json(), "kept": c.times.kept.json(),
                    "tested": c.times.tested.json(),
                }));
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
            "{} height {height}: nodes {} boxes {} bond {} transient {} {seconds:.1} s",
            direction.name(),
            stats.nodes,
            stats.active,
            stats.max_bond,
            stats.transient
        );
        rows.push((height, stats, seconds));
    }
    let merge_seconds = begin.elapsed().as_secs_f64();

    let mut root = ready.remove(&Vec::new()).context("missing root")?;
    let begin = Instant::now();
    let (mut joins, mut join_error) = (0usize, 0.0f64);
    if settings.coarsen {
        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);
        let mut node = Node::new(
            layout,
            direction,
            sites,
            last,
            quadrature * norm,
            &mut session,
        );
        root = node.coarsen(root, &root_box)?;
        (joins, join_error) = (node.joins, node.join_error);
    }
    let coarsen_seconds = begin.elapsed().as_secs_f64();
    let begin = Instant::now();
    let mut kept = Vec::new();
    visit(&root, &mut kept);
    // MEASURE=0 skips this overlap, which is slow with three axes; the error
    // bound of the merges then stands in for it. A dense check is still made.
    let skip = std::env::var("MEASURE").as_deref() == Ok("0");
    ensure!(!(skip && finish), "+f needs the measured error");
    // |y - F x| for the forward; for the inverse |z - F^-1 y| = |F z - y|, as F
    // is unitary, so the output plays the input part.
    let measured = match direction {
        _ if skip => application_error + rows.iter().map(|(_, s, _)| s.error).sum::<f64>(),
        Direction::Forward => {
            let inputs: Vec<(Vec<usize>, &Sub)> =
                leaves.iter().map(|l| (l.path(), &l.value)).collect();
            overlap_error::measure(&kept, &inputs, layout, sites, lanes_count)?
        }
        Direction::Inverse => {
            let outputs: Vec<Sub> = leaves.iter().map(|l| l.value.clone()).collect();
            let inputs: Vec<(Vec<usize>, &Sub)> = kept.iter().map(|k| (Vec::new(), k)).collect();
            overlap_error::measure(&outputs, &inputs, layout, sites, lanes_count)?
        }
    };
    let measure_seconds = begin.elapsed().as_secs_f64();
    let onto = match onto {
        Some(target) => {
            ensure!(
                finish && measured < allowance,
                "a given partition needs +f and a met tolerance"
            );
            let budget = allowance - measured;
            let mut done = put_onto(&kept, target, budget, direction, sites, last, layout)?;
            done.error = (measured + done.error) / norm;
            Some(done)
        }
        None => None,
    };
    drop(kept);
    eprintln!(
        "{} measured error {:.3e} in {measure_seconds:.1} s",
        direction.name(),
        measured / norm
    );
    let begin = Instant::now();
    let mut guaranteed = measured;
    let mut finish_bonds = (0usize, 0usize);
    if finish {
        ensure!(
            measured < allowance,
            "the merges already miss the tolerance"
        );
        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);
        let mut node = Node::new(
            layout,
            direction,
            sites,
            last,
            allowance - measured,
            &mut session,
        );
        // FINISH_CARRY=reduced carries reduced sums upward. It bounded the
        // carried bond poorly (456 -> 291 at R = 12) and doubled the time, so
        // exact sums stay the default.
        let raw = std::env::var("FINISH_CARRY").as_deref() != Ok("reduced");
        let (tree, _, error2, _) = node.finish(root, &root_box, raw)?;
        root = tree;
        guaranteed += error2.sqrt();
        joins = node.joins;
        finish_bonds = (node.stats.transient, node.stats.max_bond);
        eprintln!(
            "finish looked at {} boxes; largest sum bond {}, largest carried bond {}",
            node.visited, finish_bonds.0, finish_bonds.1
        );
        ensure!(
            guaranteed <= allowance * (1.0 + 1e-2),
            "the last step missed its budget"
        );
    }
    let finish_seconds = begin.elapsed().as_secs_f64();
    let total_seconds = begin_all.elapsed().as_secs_f64();
    let mut out = Vec::new();
    leaves_of(root, &mut Vec::new(), &mut out);
    let final_params: usize = out.iter().map(|l| parameters(&l.value)).sum();
    let final_bond = out
        .iter()
        .map(|l| l.value.max_bond_dim())
        .max()
        .unwrap_or(0);
    let peak_rss = peak_rss_gib();
    let mut sum = Stats::default();
    for (_, stats, _) in &rows {
        sum.add(*stats);
    }
    let (retained_height, retained) = rows
        .iter()
        .map(|(h, s, _)| (*h, s.max_bond))
        .max_by_key(|&(h, b)| (b, std::cmp::Reverse(h)))
        .unwrap_or((0, 0));
    let transient_height = rows
        .iter()
        .max_by_key(|(h, s, _)| (s.transient, std::cmp::Reverse(*h)))
        .map_or(0, |r| r.0);
    let report = json!({
        "direction": direction.name(), "work_rule": settings.work_name,
        "resolved_cap": match work { Rule::Cap(cap) => Some(cap), _ => None },
        "final_rule": settings.last_name, "policy": settings.policy,
        "finish": finish, "coarsen": settings.coarsen, "node_budget": budget_report,
        "input": {
            "leaves": leaves.len(), "max_bond": input_bond, "params": input_params,
            "bonds": bond_histogram(leaves.iter().map(|l| &l.value)),
            "depths": leaf_depths, "rounds": rounds,
        },
        "level0_seconds": level0_seconds, "merge_seconds": merge_seconds,
        "measure_seconds": measure_seconds, "finish_seconds": finish_seconds,
        "coarsen_seconds": coarsen_seconds, "total_seconds": total_seconds,
        "peak_rss_gib": peak_rss,
        "level0_raw": {"items": leaves.len(), "max_bond": image_bond,
            "params": image_params, "bond_cube_sum": image_cubes, "bonds": image_bonds},
        "retained_peak": {"bond": retained, "height": retained_height},
        "transient_peak": {"bond": sum.transient, "height": transient_height},
        "root_bond_before_finish": rows[rows.len() - 1].1.max_bond,
        "boxes": sum.active,
        "active_per_leaf": sum.active as f64 / leaves.len() as f64,
        "bond_square_sum": sum.squares, "bond_cube_sum": sum.cubes,
        "bond_cube_sum_per_leaf": sum.cubes / leaves.len() as f64,
        "params": sum.params,
        "round_budget": quadrature * norm, "level0_quadrature": settings.level0_quadrature,
        "peak_live_params": live_rows.iter().map(|l| l.1).max(),
        "absolute_tolerance": allowance, "application_error_bound": application_error,
        "error_bound": application_error + sum.error,
        "measured_error": (!skip).then_some(measured / norm), "guaranteed_error": guaranteed / norm,
        "finish_carry": if std::env::var("FINISH_CARRY").as_deref() == Ok("reduced") { "reduced" } else { "raw" },
        "finish_max_sum_bond": finish_bonds.0, "finish_max_carried_bond": finish_bonds.1,
        "joins": joins, "join_error": join_error,
        "local_joins": {"enabled": settings.join, "share": settings.join_share,
            "guided": settings.guided, "tries": sum.join_tries, "accepted": sum.joins,
            "any_axis": settings.any_axis, "last_axis_first": settings.last_axis_first,
            "accepted_by_axis": sum.axis_joins,
            "joined_before": sum.joined_before, "resplit": sum.resplit,
            "over_cap": sum.over_cap, "over_cap_bond": sum.over_cap_bond},
        "kept_peak": rows.iter().map(|(h, s, _)| (s.kept_bond, *h)).max_by_key(|&(b, h)| (b, std::cmp::Reverse(h))).map(|(b, h)| json!({"bond": b, "height": h})),
        "final": {"regions": out.len(), "max_bond": final_bond, "params": final_params,
            "bonds": bond_histogram(out.iter().map(|l| &l.value))},
        "rounds": rows.iter().zip(&live_rows).map(|((height, s, seconds), live)| json!({
            "live_boxes": live.0, "live_params": live.1,
            "height": height, "nodes": s.nodes, "active": s.active, "max_bond": s.max_bond,
            "transient": s.transient, "params": s.params, "bond_square_sum": s.squares, "bond_cube_sum": s.cubes,
            "splits": s.splits, "seconds": seconds, "node_seconds": s.node_seconds,
            "kept_bond": s.kept_bond, "join_tries": s.join_tries, "joins": s.joins, "axis_joins": s.axis_joins,
            "joined_before": s.joined_before, "resplit": s.resplit,
            "over_cap": s.over_cap, "over_cap_bond": s.over_cap_bond,
            "plan_seconds": s.plan_seconds, "join_add_seconds": s.join_times.add,
            "join_accepted": s.join_times.accepted.json(),
            "join_rejected": s.join_times.rejected.json(),
        })).collect::<Vec<_>>(),
        "box_times": box_times,
        "width_products": bins.iter().map(|((height, eta), b)| json!({
            "height": height, "log2_eta": eta, "count": b.count, "pairs": b.pairs,
            "zero": b.zero, "probed": b.probed, "split": b.split, "bond_sum": b.bond_sum,
            "bond_max": b.bond_max, "transient_max": b.transient_max,
            "cubes_before": b.cubes_before, "cubes_kept": b.cubes_kept,
            "boxes_kept": b.boxes_kept,
        })).collect::<Vec<_>>(),
    });
    Ok((out, report, onto))
}

/// A result on a given partition; see [`put_onto`].
struct Onto {
    leaves: Vec<Leaf>,
    /// Bound on the error, relative once `transform_tree` returns it.
    error: f64,
    /// Relative norm of the pieces outside the given partition, which are lost.
    outside: f64,
    /// Largest bond of an exact sum before its compression.
    sum_bond: usize,
    seconds: f64,
}

/// Put the disjoint `pieces` of a transform on the partition of `target`
/// instead of searching one: every target box gets the exact sum of the pieces
/// inside it, compressed once within its volume share of `budget`, as the last
/// step does.
fn put_onto(
    pieces: &[Sub],
    target: &[Leaf],
    budget: f64,
    direction: Direction,
    sites: &[DynIndex],
    rule: Rule,
    layout: Layout,
) -> Result<Onto> {
    let begin = Instant::now();
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let mut node = Node::new(layout, direction, sites, rule, budget, &mut session);
    let box_of = |value: &Sub| {
        fixed_box(value.projector(), sites, layout, |axis, p| {
            direction.output_site(layout, axis, p)
        })
    };
    let mut total2 = 0.0;
    for piece in pieces {
        total2 += piece.norm_on_session(node.session)?.powi(2);
    }
    let (mut leaves, mut inside2, mut error2, mut sum_bond) = (Vec::new(), 0.0, 0.0, 0);
    for leaf in target {
        let region = box_of(&leaf.value);
        let projector = node.projector(&region)?;
        let mut sum: Option<Sub> = None;
        for piece in pieces {
            let Some(common) = intersection(&box_of(piece), &region) else {
                continue;
            };
            let Some(part) = node.project(piece, &common)? else {
                continue;
            };
            inside2 += part.norm_on_session(node.session)?.powi(2);
            let part = Sub::new_on_session(part.into_data(), projector.clone(), node.session)?;
            sum = Some(match sum {
                Some(sum) => sum.add_on_session(&part, node.session)?,
                None => part,
            });
        }
        let Some(sum) = sum else { continue };
        sum_bond = sum_bond.max(sum.max_bond_dim());
        let (value, residual) = node.compress(&sum, &region)?;
        error2 += residual * residual;
        if let Some(value) = value {
            leaves.push(Leaf {
                splits: leaf.splits.clone(),
                value,
            });
        }
    }
    let outside2 = (total2 - inside2).max(0.0);
    Ok(Onto {
        leaves,
        error: (error2 + outside2).sqrt(),
        outside: (outside2 / total2).sqrt(),
        sum_bond,
        seconds: begin.elapsed().as_secs_f64(),
    })
}

/// Per-height totals of the fixed-k-tree oracle, over all k leaves.
#[derive(Default, Clone)]
struct OracleLevel {
    /// Nonzero retained terms v_{A,B} and their parameters.
    terms: usize,
    params: usize,
    /// Largest retained bond, after compression.
    max_bond: usize,
    /// Largest bond before compression: a restricted Level 0 image at height
    /// 0, the sum of the two children above it.
    raw: usize,
    cubes: f64,
    error2: f64,
    /// Work summed over threads, excluding the children.
    seconds: f64,
}

impl OracleLevel {
    fn add(&mut self, other: &Self) {
        self.terms += other.terms;
        self.params += other.params;
        self.max_bond = self.max_bond.max(other.max_bond);
        self.raw = self.raw.max(other.raw);
        self.cubes += other.cubes;
        self.error2 += other.error2;
        self.seconds += other.seconds;
    }
}

/// One compressed term v_{A,B}: the k leaf B, the r node A (its position among
/// the sorted tree paths), its height, the bond before and after compression,
/// the measured residual and the residual it was allowed.
#[derive(Clone, Copy)]
struct OracleRecord {
    job: usize,
    node: usize,
    height: usize,
    raw: usize,
    bond: usize,
    residual: f64,
    allowance: f64,
}

/// What one oracle worker returns.
#[derive(Default)]
struct OracleWork {
    values: Vec<(usize, Option<Sub>)>,
    levels: Vec<OracleLevel>,
    records: Vec<OracleRecord>,
}

/// How an inverse splits its error budget over the r nodes. Every split has the
/// same sum of squared node budgets, that of [`Self::Norm`].
#[derive(Clone, Copy)]
enum NodeBudget {
    /// In proportion to the node norm |F_A|, as the merges of `transform_tree`.
    Norm,
    /// The same absolute budget for every node.
    Equal,
    /// `max(lambda * norm budget, phi * E * sqrt(volume of A))`. `E` bounds the
    /// error of the forward output, and its share by volume estimates the
    /// forward error inside A. `phi` is set so that the floors of all nodes
    /// together take this share of the total, and `lambda` by the total.
    Floor(f64),
}

impl NodeBudget {
    /// `oracle`, `oracle-equal` or `oracle-floor:SHARE`; `None` for other rules.
    fn parse(rule: &str) -> Result<Option<Self>> {
        Ok(match rule {
            "oracle" => Some(Self::Norm),
            "oracle-equal" => Some(Self::Equal),
            _ => match rule.strip_prefix("oracle-floor:") {
                Some(share) => Some(Self::floor(share)?),
                None => None,
            },
        })
    }

    fn floor(share: &str) -> Result<Self> {
        let share: f64 = share.parse()?;
        ensure!(share > 0.0 && share < 1.0, "a floor share lies in (0, 1)");
        Ok(Self::Floor(share))
    }

    /// The budget of every r node, and a report. `scale` is the norm budget per
    /// unit of node norm, `input_error` the absolute error of the r input.
    fn split(
        self,
        weights: &BTreeMap<Vec<usize>, f64>,
        node_boxes: &BTreeMap<Vec<usize>, RBox>,
        scale: f64,
        input_error: f64,
    ) -> Result<(BTreeMap<Vec<usize>, f64>, Value)> {
        let norm: Vec<f64> = weights.values().map(|w| scale * w.sqrt()).collect();
        let square = |b: &[f64]| b.iter().map(|b| b * b).sum::<f64>();
        let total = square(&norm);
        let (budgets, detail) = match self {
            Self::Norm => (norm, json!({"rule": "norm"})),
            Self::Equal => {
                let each = (total / norm.len() as f64).sqrt();
                (vec![each; norm.len()], json!({"rule": "equal"}))
            }
            Self::Floor(share) => {
                ensure!(input_error > 0.0, "the floor needs a forward error");
                let mut floor: Vec<f64> = weights
                    .keys()
                    .map(|path| {
                        let bits: usize = node_boxes[path].iter().map(|b| b.0).sum();
                        input_error * 0.5f64.powf(bits as f64 / 2.0)
                    })
                    .collect();
                let phi = (share * total / square(&floor)).sqrt();
                floor.iter_mut().for_each(|f| *f *= phi);
                let with = |lambda: f64| -> Vec<f64> {
                    let pairs = norm.iter().zip(&floor);
                    pairs.map(|(b, f)| (lambda * b).max(*f)).collect()
                };
                let (mut low, mut high) = (0.0, 1.0);
                for _ in 0..60 {
                    let middle = 0.5 * (low + high);
                    if square(&with(middle)) <= total {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
                let raised = norm.iter().zip(&floor).filter(|(b, f)| low * **b < **f);
                let detail = json!({"rule": "floor", "share": share, "phi": phi,
                    "lambda": low, "nodes_on_floor": raised.count(),
                    "input_error": input_error});
                (with(low), detail)
            }
        };
        let used = square(&budgets);
        ensure!(
            (used / total - 1.0).abs() < 1e-9,
            "the split changes the total budget"
        );
        let paths = weights.keys().cloned();
        Ok((paths.zip(budgets).collect(), detail))
    }
}

/// What the oracle needs on every k leaf.
struct OracleTree<'a> {
    images: &'a BTreeMap<Vec<usize>, Sub>,
    heights: &'a BTreeMap<Vec<usize>, usize>,
    /// Absolute L2 error every r node may make over the whole k domain.
    budgets: &'a BTreeMap<Vec<usize>, f64>,
    scale: f64,
}

/// v_{A,B} = P_B F^-1 (P_A y) for the r subtree `path` (A) on the k leaf
/// `region` (B), compressed within the node budget share of B.
fn oracle_term(
    node: &mut Node,
    tree: &OracleTree,
    path: &mut Vec<usize>,
    (job, region): (usize, &RBox),
    work: &mut OracleWork,
) -> Result<Option<Sub>> {
    let height = tree.heights[&*path];
    let mut children = Vec::new();
    if !tree.images.contains_key(&*path) {
        for bit in 0..2 {
            path.push(bit);
            if tree.heights.contains_key(&*path) {
                children.extend(oracle_term(node, tree, path, (job, region), work)?);
            }
            path.pop();
        }
    }
    let start = Instant::now();
    let source = match tree.images.get(&*path) {
        Some(image) => node.project(image, region)?,
        None => {
            let mut sum: Option<Sub> = None;
            for child in children {
                sum = Some(match sum {
                    Some(sum) => sum.add_on_session(&child, node.session)?,
                    None => child,
                });
            }
            sum
        }
    };
    let level = &mut work.levels[height];
    let value = match source {
        Some(source) => {
            let raw = source.max_bond_dim();
            level.raw = level.raw.max(raw);
            node.budget = tree.budgets[&*path];
            let (value, residual) = node.compress(&source, region)?;
            level.error2 += residual * residual;
            let fixed: usize = region.iter().map(|b| b.0).sum();
            work.records.push(OracleRecord {
                job,
                node: tree.heights.range(..path.clone()).count(),
                height,
                raw,
                bond: value.as_ref().map_or(0, Sub::max_bond_dim),
                residual,
                allowance: node.budget * 0.5f64.powf(fixed as f64 / 2.0),
            });
            if let Some(value) = &value {
                let bond = value.max_bond_dim();
                level.terms += 1;
                level.params += parameters(value);
                level.max_bond = level.max_bond.max(bond);
                level.cubes += (bond as f64).powi(3);
            }
            value
        }
        None => None,
    };
    level.seconds += start.elapsed().as_secs_f64();
    Ok(value)
}

/// Experiment 1 of tensor4all-meta#194: the inverse on the fixed k leaves of
/// the original input, `k_leaves`, of which only the geometry is used.
///
/// Every k leaf B runs the whole r merge tree of `leaves` on its own: Level 0
/// images restricted to B, then sums of siblings on B, each recompressed
/// within the node budget share of B. No cap, split or join; no last step. The
/// leaves are streamed over the lanes, so at most one tree path per lane is
/// alive besides the shared Level 0 images.
///
/// With `dump`, files starting with that path receive every term's record, the
/// tree, and the dense values of the term with the largest retained bond.
fn oracle_inverse(
    sites: &[DynIndex],
    leaves: &[Leaf],
    k_leaves: &[Leaf],
    settings: &Settings,
    (budget, input_error): (NodeBudget, f64),
    dump: Option<&str>,
) -> Result<(Vec<Leaf>, Value)> {
    let direction = Direction::Inverse;
    let layout = settings.layout;
    let prepared = level_zero(direction, sites, leaves, settings)?;
    let rounds = prepared.rounds;
    // The quadrature policy: the same per-node budget as the merges of
    // `transform_tree`, through the root.
    let scale = (prepared.allowance - prepared.application_error)
        / (prepared.norm * (rounds as f64).sqrt());
    let (budgets, budget_report) =
        budget.split(&prepared.weights, &prepared.node_boxes, scale, input_error)?;
    let boxes: Vec<RBox> = k_leaves
        .iter()
        .map(|l| {
            fixed_box(l.value.projector(), sites, layout, |axis, p| {
                direction.output_site(layout, axis, p)
            })
        })
        .collect();
    let tree = OracleTree {
        images: &prepared.images,
        heights: &prepared.heights,
        budgets: &budgets,
        scale,
    };
    let begin = Instant::now();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let results = std::thread::scope(|scope| -> Result<Vec<_>> {
        let workers: Vec<_> = (0..settings.lanes)
            .map(|_| {
                scope.spawn(|| -> Result<OracleWork> {
                    let mut engine = CpuEngine::serial();
                    let mut session = Session::new(&mut engine);
                    let mut node = Node::new(
                        layout,
                        direction,
                        sites,
                        Rule::Cap(usize::MAX),
                        0.0,
                        &mut session,
                    );
                    let mut work = OracleWork {
                        levels: vec![OracleLevel::default(); rounds],
                        ..Default::default()
                    };
                    loop {
                        let job = next.fetch_add(1, Ordering::Relaxed);
                        let Some(region) = boxes.get(job) else {
                            return Ok(work);
                        };
                        let value = oracle_term(
                            &mut node,
                            &tree,
                            &mut Vec::new(),
                            (job, region),
                            &mut work,
                        )?;
                        work.values.push((job, value));
                        let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if finished % 256 == 0 {
                            eprintln!(
                                "oracle: {finished} of {} k leaves, {:.1} s",
                                boxes.len(),
                                begin.elapsed().as_secs_f64()
                            );
                        }
                    }
                })
            })
            .collect();
        let mut all = Vec::new();
        for worker in workers {
            all.push(worker.join().map_err(|_| anyhow!("a worker panicked"))??);
        }
        Ok(all)
    })?;
    let merge_seconds = begin.elapsed().as_secs_f64();
    let mut levels = vec![OracleLevel::default(); rounds];
    let mut out = Vec::new();
    let mut records = Vec::new();
    for work in results {
        for (level, other) in levels.iter_mut().zip(&work.levels) {
            level.add(other);
        }
        records.extend(work.records);
        for (job, value) in work.values {
            if let Some(value) = value {
                out.push((job, value));
            }
        }
    }
    out.sort_by_key(|o| o.0);
    let out: Vec<Leaf> = out
        .into_iter()
        .map(|(job, value)| Leaf {
            splits: k_leaves[job].splits.clone(),
            value,
        })
        .collect();
    eprintln!("oracle merges done: {merge_seconds:.1} s");
    records.sort_by_key(|r| (r.job, r.node));
    let peak_record = *records
        .iter()
        .max_by_key(|r| (r.bond, std::cmp::Reverse((r.height, r.job, r.node))))
        .context("the oracle kept no term")?;
    let total_seconds = prepared.begin_all.elapsed().as_secs_f64();
    if let Some(dump) = dump {
        dump_oracle(dump, sites, &prepared, &tree, &boxes, &out, &records)?;
    }

    let begin = Instant::now();
    let outputs: Vec<Sub> = leaves.iter().map(|l| l.value.clone()).collect();
    let inputs: Vec<(Vec<usize>, &Sub)> = out.iter().map(|k| (Vec::new(), &k.value)).collect();
    let measured = overlap_error::measure(&outputs, &inputs, layout, sites, settings.lanes)?;
    let measure_seconds = begin.elapsed().as_secs_f64();
    let total_seconds = total_seconds + measure_seconds;
    let peak_rss = peak_rss_gib();
    let norm = prepared.norm;
    let error2: f64 = levels.iter().map(|l| l.error2).sum();
    let chi_p = k_leaves
        .iter()
        .map(|l| l.value.max_bond_dim())
        .max()
        .unwrap_or(0);
    let (peak_height, peak) = levels
        .iter()
        .enumerate()
        .map(|(h, l)| (h, l.max_bond))
        .max_by_key(|&(h, b)| (b, std::cmp::Reverse(h)))
        .unwrap_or((0, 0));
    let mut node_counts = vec![0usize; rounds];
    for height in prepared.heights.values() {
        node_counts[*height] += 1;
    }
    let final_bond = out
        .iter()
        .map(|l| l.value.max_bond_dim())
        .max()
        .unwrap_or(0);
    eprintln!(
        "oracle: retained peak {peak} at height {peak_height}, measured error {:.3e}",
        measured / norm
    );
    let report = json!({
        "direction": "inverse", "work_rule": "oracle", "policy": settings.policy,
        "node_budget": budget_report,
        "eps": settings.eps,
        "finish": false,
        "input": {
            "leaves": leaves.len(), "max_bond": prepared.input_bond,
            "params": prepared.input_params,
            "bonds": bond_histogram(leaves.iter().map(|l| &l.value)),
            "depths": prepared.leaf_depths, "rounds": rounds,
        },
        "k_leaves": k_leaves.len(), "chi_p": chi_p,
        "level0_seconds": prepared.level0_seconds, "merge_seconds": merge_seconds,
        "measure_seconds": measure_seconds, "finish_seconds": 0.0,
        "total_seconds": total_seconds, "peak_rss_gib": peak_rss,
        "level0_raw": {"items": leaves.len(), "max_bond": prepared.image_bond,
            "params": prepared.image_params, "bond_cube_sum": prepared.image_cubes,
            "bonds": prepared.image_bonds},
        "retained_peak": {"bond": peak, "height": peak_height,
            "k_leaf": peak_record.job, "r_node": peak_record.node,
            "raw_bond": peak_record.raw},
        "chi_ratio": peak as f64 / chi_p.max(1) as f64,
        "absolute_tolerance": prepared.allowance,
        "application_error_bound": prepared.application_error,
        "error_bound": prepared.application_error + error2.sqrt(),
        "measured_error": measured / norm,
        "final": {"regions": out.len(), "max_bond": final_bond,
            "params": out.iter().map(|l| parameters(&l.value)).sum::<usize>(),
            "bonds": bond_histogram(out.iter().map(|l| &l.value))},
        "rounds": levels.iter().enumerate().map(|(height, l)| json!({
            "height": height, "nodes": node_counts[height], "terms": l.terms,
            "params": l.params, "max_bond": l.max_bond, "raw_bond": l.raw,
            "bond_cube_sum": l.cubes, "error": l.error2.sqrt(), "cpu_seconds": l.seconds,
        })).collect::<Vec<_>>(),
    });
    Ok((out, report))
}

/// Write an array of complex numbers as little-endian (re, im) pairs of f64.
fn write_complex(path: &str, values: &[Complex64]) -> Result<()> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| [v.re.to_le_bytes(), v.im.to_le_bytes()])
        .flatten()
        .collect();
    Ok(std::fs::write(path, bytes)?)
}

/// Write `{dump}.terms.f64` (rows of k leaf, r node, height, raw bond, retained
/// bond, residual, allowance), `{dump}.tree.json` (the r nodes, the k leaves and
/// the link dimensions of every root term) and `{dump}.peak.c128` (the dense
/// full-grid values, in natural k order, of the term with the largest bond).
fn dump_oracle(
    dump: &str,
    sites: &[DynIndex],
    prepared: &Prepared,
    tree: &OracleTree,
    boxes: &[RBox],
    out: &[Leaf],
    records: &[OracleRecord],
) -> Result<()> {
    let layout = Layout {
        dims: boxes[0].len(),
        bits: sites.len() / boxes[0].len(),
    };
    let bytes: Vec<u8> = records
        .iter()
        .flat_map(|r| {
            [
                r.job as f64,
                r.node as f64,
                r.height as f64,
                r.raw as f64,
                r.bond as f64,
                r.residual,
                r.allowance,
            ]
        })
        .flat_map(f64::to_le_bytes)
        .collect();
    std::fs::write(format!("{dump}.terms.f64"), bytes)?;

    let peak = records
        .iter()
        .max_by_key(|r| (r.bond, std::cmp::Reverse((r.height, r.job, r.node))))
        .context("the oracle kept no term")?;
    let mut path = prepared
        .heights
        .keys()
        .nth(peak.node)
        .context("a record of no tree node")?
        .clone();
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let mut node = Node::new(
        layout,
        Direction::Inverse,
        sites,
        Rule::Cap(usize::MAX),
        0.0,
        &mut session,
    );
    let mut work = OracleWork {
        levels: vec![OracleLevel::default(); prepared.rounds],
        ..Default::default()
    };
    let value = oracle_term(
        &mut node,
        tree,
        &mut path,
        (peak.job, &boxes[peak.job]),
        &mut work,
    )?
    .context("the peak term vanished")?;
    ensure!(
        value.max_bond_dim() == peak.bond,
        "the peak term is not reproducible"
    );
    let links = value.data().link_dims();
    let peak_leaf = Leaf {
        splits: Vec::new(),
        value,
    };
    write_complex(
        &format!("{dump}.peak.c128"),
        &dense_of(&[peak_leaf], sites, layout, true)?,
    )?;
    let tree = json!({
        "scale": tree.scale, "norm": prepared.norm, "allowance": prepared.allowance,
        "application_error": prepared.application_error,
        "peak": {"k_leaf": peak.job, "r_node": peak.node, "height": peak.height,
            "bond": peak.bond, "raw_bond": peak.raw, "residual": peak.residual,
            "allowance": peak.allowance, "links": links},
        "nodes": prepared.heights.iter().map(|(path, height)| json!({
            "path": path, "height": height, "box": prepared.node_boxes[path],
            "weight": prepared.weights[path], "budget": tree.budgets[path],
        })).collect::<Vec<_>>(),
        "k_leaves": boxes,
        "roots": out.iter().map(|l| json!({
            "box": fixed_box(l.value.projector(), sites, layout, |axis, p| {
                Direction::Inverse.output_site(layout, axis, p)
            }),
            "links": l.value.data().link_dims(),
        })).collect::<Vec<_>>(),
    });
    Ok(std::fs::write(
        format!("{dump}.tree.json"),
        tree.to_string(),
    )?)
}

/// The sampled model on the full grid, in row-major natural k order.
pub(super) fn model_grid(model: Model, layout: Layout, temperature: f64) -> Vec<Complex64> {
    let size = 1usize << layout.bits;
    (0..1usize << layout.sites())
        .map(|natural| {
            let k: Vec<f64> = (0..layout.dims)
                .map(|axis| {
                    let n = (natural >> (layout.bits * (layout.dims - 1 - axis))) & (size - 1);
                    2.0 * PI * n as f64 / size as f64
                })
                .collect();
            model.green(&k, temperature)
        })
        .collect()
}

/// The input k patches of the forward transform, as merge-tree leaves.
fn input_leaves(
    g: &[Complex64],
    layout: Layout,
    sites: &[DynIndex],
    eps: f64,
    cap: usize,
    lanes: usize,
) -> Result<Vec<Leaf>> {
    let norm2: f64 = g.iter().map(Complex64::norm_sqr).sum();
    let total2 = (INPUT_FRACTION * eps).powi(2) * norm2;
    let patches = build_patches_from(
        g,
        layout,
        sites,
        total2,
        cap,
        // PATCH_START is for checking that the skipped boxes change nothing.
        match std::env::var("PATCH_START") {
            Ok(depth) => depth.parse()?,
            Err(_) => layout.sites().saturating_sub(22),
        },
        lanes,
    )?;
    Ok(patches
        .into_iter()
        .map(|p| Leaf {
            splits: p
                .prefix
                .iter()
                .enumerate()
                .map(|(site, &bit)| (site % layout.dims, bit))
                .collect(),
            value: p.tree,
        })
        .collect())
}

/// Normalized inverse DFT over all axes of a row-major array.
pub(super) fn idft(values: &mut [Complex64], layout: Layout) {
    values.iter_mut().for_each(|v| *v = v.conj());
    dft(values, layout);
    values.iter_mut().for_each(|v| *v = v.conj());
}

/// Dense values of k leaves (natural order) or r leaves (reversed order).
fn dense_of(
    leaves: &[Leaf],
    sites: &[DynIndex],
    layout: Layout,
    k: bool,
) -> Result<Vec<Complex64>> {
    let partition =
        PartitionedTreeTN::from_subdomains(leaves.iter().map(|l| l.value.clone()).collect())?;
    if k {
        dense_values(&partition, sites, |s| layout.weight_in(s))
    } else {
        dense_values(&partition, sites, |s| layout.weight_out(s))
    }
}

/// Where the boxes of a k partition lie relative to the Fermi surface
/// ξ = Re(1/G) = 0: per box its fixed bits per axis, bond, parameters, whether
/// ξ changes sign on its grid points, the smallest |ξ| there and how many of
/// its points are near the surface, |ξ| <= `near`.
///
/// If a partition refines at the surface, its fixed bits averaged over the
/// near points exceed its fixed bits averaged over all points.
fn fermi_boxes(
    leaves: &[Leaf],
    xi: &impl Fn(usize) -> f64,
    near: f64,
    sites: &[DynIndex],
    layout: Layout,
) -> Value {
    let mut rows = Vec::with_capacity(leaves.len());
    // Fixed bits summed over all points, over near points, and the near count.
    let (mut over_all, mut over_near, mut near_points) = (0.0, 0.0, 0usize);
    // Per total number of fixed bits: [crossing boxes, other boxes].
    let mut by_depth = BTreeMap::<usize, [usize; 2]>::new();
    let mut groups = [(0usize, 0usize, 0usize, 0usize); 2];
    for leaf in leaves {
        let region = fixed_box(leaf.value.projector(), sites, layout, |axis, p| {
            Direction::Forward.input_site(layout, axis, p)
        });
        let widths: Vec<usize> = region.iter().map(|r| layout.bits - r.0).collect();
        let count: usize = widths.iter().map(|w| 1usize << w).product();
        let (mut low, mut high, mut least) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY);
        let mut close = 0usize;
        for flat in 0..count {
            let mut rest = flat;
            let mut natural = 0;
            for (axis, &(_, value)) in region.iter().enumerate().rev() {
                let width = widths[axis];
                let offset = rest & ((1 << width) - 1);
                rest >>= width;
                natural |= ((value << width) | offset) << (layout.bits * (layout.dims - 1 - axis));
            }
            let x = xi(natural);
            low = low.min(x);
            high = high.max(x);
            least = least.min(x.abs());
            close += usize::from(x.abs() <= near);
        }
        let crossing = low <= 0.0 && high >= 0.0;
        let fixed: usize = region.iter().map(|r| r.0).sum();
        over_all += (fixed * count) as f64;
        over_near += (fixed * close) as f64;
        near_points += close;
        by_depth.entry(fixed).or_default()[usize::from(!crossing)] += 1;
        let bond = leaf.value.max_bond_dim();
        let params = parameters(&leaf.value);
        let group = &mut groups[usize::from(!crossing)];
        group.0 += 1;
        group.1 += params;
        group.2 = group.2.max(bond);
        group.3 += fixed;
        let mut row: Vec<Value> = Vec::new();
        for &(depth, value) in &region {
            row.extend([json!(depth), json!(value)]);
        }
        row.extend([
            json!(bond),
            json!(params),
            json!(crossing),
            json!(least),
            json!(close),
        ]);
        rows.push(Value::Array(row));
    }
    let group = |g: (usize, usize, usize, usize)| {
        json!({"boxes": g.0, "params": g.1, "max_bond": g.2,
            "mean_fixed_bits": if g.0 > 0 { g.3 as f64 / g.0 as f64 } else { 0.0 }})
    };
    json!({
        "crossing": group(groups[0]), "other": group(groups[1]),
        "by_fixed_bits": by_depth,
        "near": near, "near_points": near_points,
        "mean_fixed_bits_over_points": over_all / (1usize << layout.sites()) as f64,
        "mean_fixed_bits_over_near_points": over_near / near_points.max(1) as f64,
        "rows": rows,
    })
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
    let model = Model::parse(name)?;
    let layout = Layout {
        dims: model.dims(),
        bits,
    };
    let settings = Settings::parse(layout, eps, lanes_count, work_rule, final_rule, policy)?;
    let begin = Instant::now();
    let g = model_grid(model, layout, temperature);
    let norm2: f64 = g.iter().map(Complex64::norm_sqr).sum();
    let sites: Vec<DynIndex> = (0..layout.sites()).map(|_| DynIndex::new_dyn(2)).collect();
    let leaves = input_leaves(&g, layout, &sites, eps, cap, lanes_count)?;
    drop(g);
    let input_seconds = begin.elapsed().as_secs_f64();
    let input_rss = peak_rss_gib();
    let kept: f64 = leaves
        .iter()
        .map(|l| Ok(l.value.norm()?.powi(2)))
        .sum::<Result<f64>>()?;
    // TT-SVD projects orthogonally, so the lost norm is the input error.
    let input_error = ((norm2 - kept).max(0.0) / norm2).sqrt();
    let (output, mut report, _) =
        transform_tree(Direction::Forward, &sites, &leaves, &settings, None, None)?;
    // Three dense arrays no longer fit beyond 2^26 points; the measured error
    // still covers those runs.
    let (mut true_error, mut dense_error) = (None, None);
    if layout.sites() <= 26 {
        let y = dense_of(&output, &sites, layout, false)?;
        let mut reference = dense_of(&leaves, &sites, layout, true)?;
        dft(&mut reference, layout);
        dense_error = Some(rel_l2(&y, &reference));
        drop(reference);
        let mut reference = model_grid(model, layout, temperature);
        dft(&mut reference, layout);
        true_error = Some(rel_l2(&y, &reference));
    }
    let extra = json!({
        "method": "C", "model": name, "bits": bits, "temperature": temperature, "eps": eps,
        "cap": cap, "lanes": lanes_count,
        "level0_application": std::env::var("LEVEL0").unwrap_or_else(|_| "fit".into()),
        "input_peak_rss_gib": input_rss, "input_seconds": input_seconds,
        "input_error": input_error, "patches": leaves.len(),
        "error_vs_true": true_error, "error_vs_input_dft": dense_error,
    });
    if let (Value::Object(report), Value::Object(extra)) = (&mut report, extra) {
        report.extend(extra);
    }
    println!("{report}");
    Ok(())
}

/// The norm of a partition into orthogonal patches.
/// Give freed heap memory back to the system: glibc keeps gigabytes of it after
/// the transforms, which the dense checks then lack.
fn release_free_memory() {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> i32;
    }
    let rss = || {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let line = status.lines().find(|l| l.starts_with("VmRSS"));
        line.unwrap_or("VmRSS unknown").to_string()
    };
    let before = rss();
    // SAFETY: glibc's malloc_trim takes no pointers and is thread-safe.
    unsafe { malloc_trim(0) };
    eprintln!("before the dense checks: {before}, trimmed to {}", rss());
}

fn forward_norm(leaves: &[Leaf]) -> Result<f64> {
    let squares = leaves.iter().map(|l| Ok(l.value.norm()?.powi(2)));
    Ok(squares.sum::<Result<f64>>()?.sqrt())
}

/// Split every output patch while its bond exceeds `cap`, within `budget` for the
/// whole grid. Returns the patches and a report.
fn final_split(
    direction: Direction,
    leaves: &[Leaf],
    cap: usize,
    budget: f64,
    sites: &[DynIndex],
    layout: Layout,
) -> Result<(Vec<Leaf>, Value)> {
    let begin = Instant::now();
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let mut node = Node::new(
        layout,
        direction,
        sites,
        Rule::Cap(cap),
        budget,
        &mut session,
    );
    let mut out = Vec::new();
    for leaf in leaves {
        let region = fixed_box(leaf.value.projector(), sites, layout, |axis, p| {
            direction.output_site(layout, axis, p)
        });
        let tree = node.candidate(&region, Some(leaf.value.clone()), false, None)?;
        leaves_of(tree, &mut leaf.splits.clone(), &mut out);
    }
    let report = json!({
        "cap": cap, "budget": budget, "regions": out.len(),
        "params": out.iter().map(|l| parameters(&l.value)).sum::<usize>(),
        "max_bond": out.iter().map(|l| l.value.max_bond_dim()).max(),
        "bonds": bond_histogram(out.iter().map(|l| &l.value)),
        "seconds": begin.elapsed().as_secs_f64(),
    });
    Ok((out, report))
}

/// An inverse rule with its suffixes: `RULE[~TAU][@TOL]`.
struct InverseRule<'a> {
    base: &'a str,
    /// Extra rounding of every r patch, relative to its own 2-norm.
    round: Option<f64>,
    /// Tolerance of this inverse, Level 0 included, if not the forward one.
    eps: Option<f64>,
}

impl<'a> InverseRule<'a> {
    fn parse(rule: &'a str) -> Result<Self> {
        let number = |text: &str| -> Result<f64> {
            let value: f64 = text.parse()?;
            ensure!(
                value > 0.0 && value < 1.0,
                "a tolerance must lie in (0, 1), not {text}"
            );
            Ok(value)
        };
        let (rest, eps) = match rule.split_once('@') {
            Some((rest, eps)) => (rest, Some(number(eps)?)),
            None => (rule, None),
        };
        let (base, round) = match rest.split_once('~') {
            Some((base, round)) => (base, Some(number(round)?)),
            None => (rest, None),
        };
        Ok(Self { base, round, eps })
    }
}

/// Round every patch on its own to the relative 2-norm error `tau`, measured
/// over all its bonds together. The patches are disjoint, so `tau` also bounds
/// the relative change of the whole. Returns the patches and a report.
fn round_patches(leaves: &[Leaf], tau: f64) -> Result<(Vec<Leaf>, Value)> {
    let begin = Instant::now();
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    let (mut out, mut lost2, mut norm2) = (Vec::with_capacity(leaves.len()), 0.0, 0.0);
    for leaf in leaves {
        let norm = leaf.value.norm_on_session(&mut session)?;
        let (value, residual) =
            truncate_toward_allowance_on_session(&leaf.value, &0, tau * norm, &mut session)?;
        ensure!(
            residual <= tau * norm,
            "a patch exceeds its rounding budget"
        );
        lost2 += residual * residual;
        norm2 += norm * norm;
        out.push(Leaf {
            splits: leaf.splits.clone(),
            value,
        });
    }
    let seconds = begin.elapsed().as_secs_f64();
    let side = |leaves: &[Leaf]| {
        json!({
            "max_bond": leaves.iter().map(|l| l.value.max_bond_dim()).max(),
            "params": leaves.iter().map(|l| parameters(&l.value)).sum::<usize>(),
            "bonds": bond_histogram(leaves.iter().map(|l| &l.value)),
        })
    };
    let report = json!({
        "tau": tau, "seconds": seconds, "measured_change": (lost2 / norm2).sqrt(),
        "before": side(leaves), "after": side(&out),
    });
    Ok((out, report))
}

/// Forward k -> r with one rule, then r -> k with each of `inverse_rules` on the
/// same forward output, as it is: its partition is the inverse input
/// partition, and the inverse finds its own k partition. Dense checks run after
/// all transforms, so that their arrays do not count in the transform peaks.
///
/// Every inverse rule may carry its own tolerance and an extra rounding of the
/// forward output, see [`InverseRule`]. With `DUMP_DIR` set, the dense arrays
/// (`x`, `y` and per inverse `z` and a rounded `y`), the oracle records and each
/// inverse report go to that directory.
#[allow(clippy::too_many_arguments)]
pub(super) fn roundtrip(
    name: &str,
    bits: usize,
    temperature: f64,
    eps: f64,
    cap: usize,
    lanes_count: usize,
    forward_rule: &str,
    inverse_rules: &str,
    final_rule: &str,
    policy: &str,
) -> Result<()> {
    let model = Model::parse(name)?;
    let layout = Layout {
        dims: model.dims(),
        bits,
    };
    // A forward rule with flags is read as an inverse rule: the forward then runs
    // under the settings of the inverse.
    let matched = match forward_rule.contains('+') {
        true => Some(InverseRule::parse(forward_rule)?),
        false => None,
    };
    let plain = matched.as_ref().map_or(forward_rule, |_| "32");
    // `RULE@TOL` runs the forward a second time at the tolerance TOL.
    let (forward_rule, tight) = match plain.split_once('@') {
        Some((rule, tight)) => (rule, Some(tight.parse::<f64>()?)),
        None => (plain, None),
    };
    let settings = Settings::parse(layout, eps, lanes_count, forward_rule, final_rule, policy)?;
    let dense = layout.sites() <= 27;
    let size = 1usize << bits;
    // ξ = Re(1/G) at a row-major natural k index; near the surface |ξ| <= πT.
    let xi = |natural: usize| {
        let k: Vec<f64> = (0..layout.dims)
            .map(|axis| {
                let n = (natural >> (bits * (layout.dims - 1 - axis))) & (size - 1);
                2.0 * PI * n as f64 / size as f64
            })
            .collect();
        model.green(&k, temperature).inv().re
    };
    let near = PI * temperature;
    let begin = Instant::now();
    let g = model_grid(model, layout, temperature);
    let norm2: f64 = g.iter().map(Complex64::norm_sqr).sum();
    let sites: Vec<DynIndex> = (0..layout.sites()).map(|_| DynIndex::new_dyn(2)).collect();
    let x = input_leaves(&g, layout, &sites, eps, cap, lanes_count)?;
    drop(g);
    let input_seconds = begin.elapsed().as_secs_f64();
    let input_rss = peak_rss_gib();
    let kept: f64 = x
        .iter()
        .map(|l| Ok(l.value.norm()?.powi(2)))
        .sum::<Result<f64>>()?;
    let input_error = ((norm2 - kept).max(0.0) / norm2).sqrt();
    eprintln!("input: {} k patches, {input_seconds:.1} s", x.len());

    let mut forward_settings = settings.clone();
    if let Some(rule) = &matched {
        ensure!(
            rule.round.is_none(),
            "~TAU rounds the input of an inverse only"
        );
        forward_settings = settings.inverse(rule.base, input_error * norm2.sqrt())?;
        forward_settings.eps = rule.eps.unwrap_or(settings.eps);
    }
    let (mut y, mut forward, _) = transform_tree(
        Direction::Forward,
        &sites,
        &x,
        &forward_settings,
        None,
        None,
    )?;
    forward["forward_eps"] = json!(forward_settings.eps);
    // The result before the final split; the inverse starts from the split one.
    let mut whole_y = None;
    if let Some(cap) = forward_settings.final_split {
        let budget = forward["round_budget"]
            .as_f64()
            .context("no round budget")?;
        let (split, report) = final_split(Direction::Forward, &y, cap, budget, &sites, layout)?;
        forward["final_split"] = report;
        whole_y = Some(std::mem::replace(&mut y, split));
    }
    // The original k tree: the axis it splits every internal box on.
    let mut guide = BTreeMap::<RBox, usize>::new();
    for leaf in &x {
        let mut region: RBox = vec![(0, 0); layout.dims];
        for &(axis, side) in &leaf.splits {
            guide.insert(region.clone(), axis);
            region = half(&region, axis, side);
        }
    }
    eprintln!("forward done: {} r regions", y.len());
    let dump_dir = std::env::var("DUMP_DIR").ok();
    if let Some(dir) = &dump_dir {
        ensure!(Path::new(dir).is_dir(), "DUMP_DIR is not a directory");
    }
    let dump_path = |name: &str| dump_dir.as_ref().map(|dir| format!("{dir}/{name}"));
    // The same x transformed at the tighter tolerance, on the r patches of `y`
    // and on its own; with the relative error bound of each.
    let mut variants: Vec<(&str, Vec<Leaf>, f64)> = Vec::new();
    let mut tight_report = Value::Null;
    if let Some(tight) = tight {
        let mut tight_settings = settings.clone();
        tight_settings.eps = tight;
        let (own, mut report, onto) = transform_tree(
            Direction::Forward,
            &sites,
            &x,
            &tight_settings,
            None,
            Some(&y),
        )?;
        let onto = onto.context("no result on the given partition")?;
        let error = report["guaranteed_error"].as_f64().context("no error")?;
        eprintln!(
            "forward at {tight:e} done: {} r regions of its own; on the {} given ones: {} left, norm outside {:.2e}, sum bond {}, {:.1} s",
            own.len(), y.len(), onto.leaves.len(), onto.outside, onto.sum_bond, onto.seconds
        );
        report["eps"] = json!(tight);
        report["same_patches"] = json!({
            "regions": onto.leaves.len(), "outside": onto.outside, "sum_bond": onto.sum_bond,
            "seconds": onto.seconds, "guaranteed_error": onto.error,
            "params": onto.leaves.iter().map(|l| parameters(&l.value)).sum::<usize>(),
            "max_bond": onto.leaves.iter().map(|l| l.value.max_bond_dim()).max(),
            "bonds": bond_histogram(onto.leaves.iter().map(|l| &l.value)),
        });
        tight_report = report;
        variants.push(("tight forward, same r patches", onto.leaves, onto.error));
        variants.push(("tight forward, own r patches", own, error));
    }
    let mut inverses = Vec::new();
    let jobs: Vec<(&str, Option<usize>)> = inverse_rules
        .split(',')
        .flat_map(|rule| {
            std::iter::once((rule, None)).chain((0..variants.len()).map(move |v| (rule, Some(v))))
        })
        .collect();
    for (number, (rule, variant)) in jobs.into_iter().enumerate() {
        let InverseRule { base, round, eps } = InverseRule::parse(rule)?;
        ensure!(
            variant.is_none() || round.is_none(),
            "a second forward and ~TAU cannot be combined"
        );
        let (rounded, rounding) = match round {
            None if variant.is_some() => {
                let leaves = variant.map(|v| &variants[v].1).into_iter().flatten();
                let copy = leaves.map(|l| Leaf {
                    splits: l.splits.clone(),
                    value: l.value.clone(),
                });
                (Some(copy.collect::<Vec<_>>()), None)
            }
            Some(tau) => {
                let (rounded, report) = round_patches(&y, tau)?;
                eprintln!("rounded y: {report}");
                (Some(rounded), Some(report))
            }
            None => (None, None),
        };
        let input = rounded.as_ref().unwrap_or(&y);
        // What the forward run knows about its error without a reference.
        let forward_error = match variant {
            Some(v) => variants[v].2,
            None => forward["guaranteed_error"]
                .as_f64()
                .context("the forward report has no error")?,
        } * forward_norm(&x)?;
        let (z, mut report) = if let Some(budget) = NodeBudget::parse(base)? {
            let mut oracle_settings = settings.clone();
            oracle_settings.eps = eps.unwrap_or(settings.eps);
            let dump = dump_path(&format!("inverse{number}"));
            oracle_inverse(
                &sites,
                input,
                &x,
                &oracle_settings,
                (budget, forward_error),
                dump.as_deref(),
            )?
        } else {
            let mut inverse_settings = settings.inverse(base, forward_error)?;
            inverse_settings.eps = eps.unwrap_or(settings.eps);
            let guide = inverse_settings.guided.then_some(&guide);
            let (z, report, _) = transform_tree(
                Direction::Inverse,
                &sites,
                input,
                &inverse_settings,
                guide,
                None,
            )?;
            (z, report)
        };
        let cap = match NodeBudget::parse(base)? {
            Some(_) => None,
            None => settings.inverse(base, forward_error)?.final_split,
        };
        let split = match cap {
            Some(cap) => {
                let budget = report["round_budget"].as_f64().context("no round budget")?;
                Some(final_split(
                    Direction::Inverse,
                    &z,
                    cap,
                    budget,
                    &sites,
                    layout,
                )?)
            }
            None => None,
        };
        if let Value::Object(report) = &mut report {
            report.insert("rule".into(), json!(rule));
            let source = variant.map_or("forward", |v| variants[v].0);
            report.insert("r_input".into(), json!(source));
            report.insert("inverse_eps".into(), json!(eps.unwrap_or(settings.eps)));
            report.insert("extra_rounding".into(), json!(rounding));
        }
        if let Some(path) = dump_path(&format!("inverse{number}.json")) {
            std::fs::write(path, report.to_string())?;
        }
        eprintln!("inverse {rule} done: {} k regions", z.len());
        inverses.push((z, report, rounded, split));
    }

    // The dense checks need the most memory. Keep the transform reports even if
    // they do not fit.
    if let Ok(path) = std::env::var("REPORT_BEFORE_CHECKS") {
        let reports: Vec<Value> = inverses
            .iter()
            .map(|(_, report, _, split)| {
                let mut report = report.clone();
                report["final_split"] = json!(split.as_ref().map(|s| &s.1));
                report
            })
            .collect();
        let all = json!({"forward": forward, "tight_forward": tight_report, "inverse": reports});
        std::fs::write(path, all.to_string())?;
    }
    drop(variants);
    release_free_memory();

    // Dense references: x, F^-1 y and the analytic G, all in natural k order.
    let begin = Instant::now();
    if dense {
        let g = model_grid(model, layout, temperature);
        let xd = dense_of(&x, &sites, layout, true)?;
        let yd = dense_of(&y, &sites, layout, false)?;
        let mut reference = xd.clone();
        dft(&mut reference, layout);
        let vs_input = rel_l2(&yd, &reference);
        reference.clone_from(&g);
        dft(&mut reference, layout);
        let vs_true = rel_l2(&yd, &reference);
        reference.clone_from(&xd);
        dft(&mut reference, layout);
        if let Some(whole) = whole_y.take() {
            let whole = dense_of(&whole, &sites, layout, false)?;
            forward["final_split"]["error_vs_input_dft"] = json!(vs_input);
            forward["error_before_final_split"] = json!(rel_l2(&whole, &reference));
        }
        if let Some(path) = dump_path("x.c128") {
            write_complex(&path, &xd)?;
        }
        if let Some(path) = dump_path("y.c128") {
            write_complex(&path, &yd)?;
        }
        let mut back = yd;
        idft(&mut back, layout);
        if let Value::Object(report) = &mut forward {
            report.insert("error_vs_input_dft".into(), json!(vs_input));
            report.insert("error_vs_true".into(), json!(vs_true));
        }
        for (number, (z, report, rounded, split)) in inverses.iter_mut().enumerate() {
            let zd = dense_of(z, &sites, layout, true)?;
            if let Some(path) = dump_path(&format!("inverse{number}.z.c128")) {
                write_complex(&path, &zd)?;
            }
            // The inverse is scored against the exact inverse of what it was
            // given, that is, of the rounded output if there is one.
            let given = match rounded {
                Some(rounded) => {
                    let mut given = dense_of(rounded, &sites, layout, false)?;
                    if let Some(path) = dump_path(&format!("inverse{number}.y.c128")) {
                        write_complex(&path, &given)?;
                    }
                    if let Value::Object(report) = report {
                        report.insert(
                            "rounded_vs_input_dft".into(),
                            json!(rel_l2(&given, &reference)),
                        );
                    }
                    idft(&mut given, layout);
                    if let Value::Object(report) = report {
                        // F is unitary, so this is also the distance to y.
                        report.insert("rounded_vs_y".into(), json!(rel_l2(&given, &back)));
                    }
                    Some(given)
                }
                None => None,
            };
            let back = given.as_ref().unwrap_or(&back);
            if let Value::Object(report) = report {
                report.insert("error_vs_inverse_dft".into(), json!(rel_l2(&zd, back)));
                report.insert("roundtrip_error_vs_input".into(), json!(rel_l2(&zd, &xd)));
                report.insert("roundtrip_error_vs_true".into(), json!(rel_l2(&zd, &g)));
            }
            drop(zd);
            if let Some((z, report)) = split {
                let zd = dense_of(z, &sites, layout, true)?;
                report["error_vs_inverse_dft"] = json!(rel_l2(&zd, back));
                report["roundtrip_error_vs_input"] = json!(rel_l2(&zd, &xd));
            }
        }
    }
    for (z, report, _, split) in &mut inverses {
        if let Some((z, report)) = split {
            report["fermi"] = fermi_boxes(z, &xi, near, &sites, layout);
        }
        if let Value::Object(report) = report {
            report.insert("fermi".into(), fermi_boxes(z, &xi, near, &sites, layout));
            report.insert("final_split".into(), json!(split.as_ref().map(|s| &s.1)));
        }
    }
    let input_fermi = fermi_boxes(&x, &xi, near, &sites, layout);
    let check_seconds = begin.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({
            "method": "C", "command": "roundtrip", "model": name, "bits": bits,
            "temperature": temperature, "eps": eps, "cap": cap, "lanes": lanes_count,
            "level0_application": std::env::var("LEVEL0").unwrap_or_else(|_| "fit".into()),
            "dense_checks": dense, "check_seconds": check_seconds,
            "input": {
                "patches": x.len(), "seconds": input_seconds, "peak_rss_gib": input_rss,
                "error_vs_true": input_error,
                "params": x.iter().map(|l| parameters(&l.value)).sum::<usize>(),
                "max_bond": x.iter().map(|l| l.value.max_bond_dim()).max(),
                "bonds": bond_histogram(x.iter().map(|l| &l.value)),
                "fermi": input_fermi,
            },
            "forward": forward, "tight_forward": tight_report,
            "inverse": inverses.into_iter().map(|(_, report, ..)| report).collect::<Vec<_>>(),
        })
    );
    Ok(())
}
