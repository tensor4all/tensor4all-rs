//! Records of what adaptive patching truncations discarded, and what the
//! `max_bond_dim` cap did to the patches of one adaptive patching operation.
//!
//! [`add_with_patching`](super::add_with_patching) and
//! [`contract_adaptive`](super::contract_adaptive) keep their signature and
//! return no report. Their `_with_report` siblings run the same computation and
//! return the report beside the partition.

use rustc_hash::FxHashMap;
use std::fmt::Debug;

use tensor4all_core::DiscardedNorm;

use crate::projector::Projector;
use crate::subdomain_tree_tn::{PatchOrderKey, SubDomainTreeTN};

/// One returned patch, what the bond cap did to it, and the Frobenius norm
/// bound discarded by its reported truncation(s).
///
/// The closing truncation of an operation applies the cutoff budget and the
/// bond cap in one sweep, so a returned patch whose bonds sit at the cap looks
/// the same whether the cap or its exact rank set them. This record separates
/// the two with both [`Self::cap_truncated`] and [`Self::discarded_norm`].
///
/// # What the numbers mean
///
/// Within one patch, the bound of a truncation sweep is the sum over its sweep
/// steps, matching [`TruncationReport`](tensor4all_treetn::TruncationReport).
/// `by_max_bond_dim` is the share that the bond cap discarded and the SVD
/// policy would have kept at each step; it is zero when the cap did not bind,
/// including when a rank only equals the cap.
///
/// - For [`add_with_patching_with_report`](super::add_with_patching_with_report),
///   [`Self::input_norm`] is the norm of this leaf entering the closing
///   truncation, and [`Self::discarded_norm`] is what that closing sweep
///   discarded. Any round-off compression from splitting a parent patch
///   (`project_if_present`) is folded into [`PatchingReport::error_bound`], so
///   the report-level bound covers the whole operation from the exact combined
///   input patches to the returned partition.
/// - For [`contract_adaptive_with_report`](super::contract_adaptive_with_report),
///   when a group sum is formed first and truncated afterwards,
///   [`Self::discarded_norm`] adds the post-sum group truncation bound and the
///   closing truncation bound by the triangle inequality, and
///   [`Self::input_norm`] is the norm before the group truncation when that
///   sweep had bonds (else the norm before the closing truncation). It does
///   **not** include error from the pairwise contractions
///   (`ContractionOptions::method`, such as zip-up truncation, variational fit
///   approximation, or randomized sketch error) or from operand projection
///   compression when a group splits, so it is not a bound on the total error
///   against the exact contraction when those stages approximate.
///
/// For a partition truncated without splitting or contraction, see
/// [`truncate_adaptive_with_report_on_session`](crate::truncate_adaptive_with_report_on_session).
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     add_with_patching_with_report, PatchSplitStrategy, PatchingOptions, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// // A chain over bits `a, b | c` whose bond keeps exact rank 2 after `a` is
/// // fixed, so a cap of 1 truncates both patches with no index left to split.
/// let (a, b, c) = (
///     DynIndex::new_dyn(2),
///     DynIndex::new_dyn(2),
///     DynIndex::new_dyn(2),
/// );
/// let bond = DynIndex::new_dyn(2);
/// let left = IdxTensor::from_dense(
///     vec![a.clone(), b, bond.clone()],
///     vec![1.0_f64, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
/// )?;
/// let right = IdxTensor::from_dense(vec![bond, c], vec![1.0_f64, 0.0, 0.0, 1.0])?;
/// let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1])?;
/// let (result, report) = add_with_patching_with_report(
///     vec![SubDomainTreeTN::from_treetn(tree)?],
///     &0,
///     &PatchingOptions {
///         cutoff: 0.0,
///         max_bond_dim: Some(1),
///         patch_order: vec![a],
///         split_strategy: PatchSplitStrategy::Sequential,
///         ..PatchingOptions::default()
///     },
/// )?;
/// assert_eq!(result.len(), 2);
/// for record in &report.patches {
///     assert!(record.cap_truncated);
///     assert_eq!(record.bond_dims, vec![1]);
///     assert!(record.discarded_norm.by_max_bond_dim > 0.0);
/// }
/// assert!(report.error_bound().by_max_bond_dim > 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PatchCapRecord {
    /// Projector of the returned patch.
    pub projector: Projector,
    /// Bond dimensions of the returned patch, sorted ascending. Empty for a
    /// patch without bonds.
    pub bond_dims: Vec<usize>,
    /// Whether the cap, not the cutoff, set a rank of this patch in the closing
    /// truncation: one of its bonds sits exactly at the cap while the same
    /// cutoff applied without the cap retains a larger bond dimension.
    ///
    /// `false` for a patch whose exact rank equals the cap, for a patch that
    /// the cutoff alone brought below the cap, and for a patch without bonds.
    /// It is a patch-level statement, not a per-bond one; the discarded norm
    /// bound and the cap's share live in [`Self::discarded_norm`].
    pub cap_truncated: bool,
    /// Frobenius norm of this patch before its reported truncation(s).
    ///
    /// Taken from [`TruncationReport::input_norm`](tensor4all_treetn::TruncationReport::input_norm)
    /// when the sweep has bonds, and from the unsquared `norm()` otherwise, so
    /// tiny patches whose squared norm underflows keep their representable norm.
    pub input_norm: f64,
    /// Upper bound on the Frobenius norm discarded by this patch's reported
    /// truncation(s), with the share forced by `max_bond_dim`.
    ///
    /// For [`add_with_patching_with_report`](super::add_with_patching_with_report),
    /// this is the closing truncation of the leaf. For
    /// [`contract_adaptive_with_report`](super::contract_adaptive_with_report),
    /// it sums the post-sum group truncation and the closing truncation by the
    /// triangle inequality (so `by_max_bond_dim` can be nonzero even when
    /// [`Self::cap_truncated`] is `false`, if `contract_options.max_bond_dim`
    /// cut the group sum).
    pub discarded_norm: DiscardedNorm,
}

impl PatchCapRecord {
    /// [`Self::discarded_norm`] divided by [`Self::input_norm`].
    ///
    /// Zero when nothing was discarded, including when [`Self::input_norm`] is
    /// zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{
    ///     add_with_patching_with_report, PatchSplitStrategy, PatchingOptions, Projector,
    ///     SubDomainTreeTN,
    /// };
    /// use tensor4all_treetn::TreeTN;
    ///
    /// // A 2 x 2 matrix diag(4, 3) with a projected dummy site so no split occurs.
    /// let (p, s0, s1, bond) = (
    ///     DynIndex::new_dyn(1),
    ///     DynIndex::new_dyn(2),
    ///     DynIndex::new_dyn(2),
    ///     DynIndex::new_dyn(2),
    /// );
    /// let left = IdxTensor::from_dense(vec![p.clone(), s0, bond.clone()], vec![1.0, 0.0, 0.0, 1.0])?;
    /// let right = IdxTensor::from_dense(vec![bond, s1], vec![4.0, 0.0, 0.0, 3.0])?;
    /// let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1])?;
    /// let patch = SubDomainTreeTN::new(tree, Projector::from_pairs([(p.clone(), 0)])?)?;
    /// let options = PatchingOptions {
    ///     cutoff: 0.0,
    ///     max_bond_dim: Some(1),
    ///     patch_order: vec![p],
    ///     split_strategy: PatchSplitStrategy::Sequential,
    ///     ..PatchingOptions::default()
    /// };
    /// let (_, report) = add_with_patching_with_report(vec![patch], &0, &options)?;
    /// assert!((report.patches[0].relative_error_bound().by_max_bond_dim - 0.6).abs() < 1e-13);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn relative_error_bound(&self) -> DiscardedNorm {
        self.discarded_norm.relative_to(self.input_norm)
    }
}

/// What the closing truncation (and, where tracked, earlier split-projection
/// or post-sum group truncations) of one adaptive patching operation did.
///
/// The per-patch records are what [`PatchCapRecord`] describes; that type
/// carries the worked example.
///
/// Different patches have disjoint supports, so their bounds combine in
/// quadrature (`hypot`). A patch dropped by
/// [`BudgetAllocation::Volume`](super::BudgetAllocation::Volume) is recorded in
/// [`Self::dropped_patches`], counts with its whole norm toward
/// [`Self::error_bound`], and the closing drop itself contributes `0.0` to
/// `by_max_bond_dim` (in [`contract_adaptive_with_report`](super::contract_adaptive_with_report),
/// any earlier post-sum group truncation's `by_max_bond_dim` is still included
/// in quadrature).
///
/// - For [`add_with_patching_with_report`](super::add_with_patching_with_report),
///   [`Self::error_bound`] combines the round-off compressions performed during
///   splits, the closing truncation of every retained leaf, and every dropped
///   patch, recursively over the split tree by orthogonality and the triangle
///   inequality. It is an upper bound on the Frobenius distance from the exact
///   combined input patches to the returned partition, up to floating-point
///   rounding.
/// - For [`contract_adaptive_with_report`](super::contract_adaptive_with_report),
///   [`Self::error_bound`] covers only the post-sum group truncations, the
///   closing truncation, and dropped patches. It does **not** include error
///   from pairwise contractions (`ContractionOptions::method`, e.g. fit
///   approximation, randomized sketches, or zip-up truncation) or from operand
///   projection compression when a group splits, so it is not a bound on the
///   total error against the exact contraction when those stages approximate.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct PatchingReport {
    /// One record per returned patch, in canonical patch order.
    pub patches: Vec<PatchCapRecord>,
    /// Patches dropped by the
    /// [`BudgetAllocation::Volume`](super::BudgetAllocation::Volume) budget in
    /// the closing truncation, as `(projector, norm_bound)` in canonical patch
    /// order.
    ///
    /// Each dropped patch counts with its whole norm toward
    /// [`Self::error_bound`], and the closing drop itself contributes `0.0` to
    /// `by_max_bond_dim`. For
    /// [`contract_adaptive_with_report`](super::contract_adaptive_with_report),
    /// `norm_bound` adds any post-sum group truncation bound to the patch norm
    /// entering the closing pass, and that earlier group truncation's
    /// `by_max_bond_dim` is included in [`Self::error_bound`] in quadrature.
    /// Reporting uses the unsquared `norm()` before the closing drop decision,
    /// so tiny dropped patches keep their representable norm even when
    /// `norm_squared` underflows to `0.0`.
    pub dropped_patches: Vec<(Projector, f64)>,
    input_norm: f64,
    error_bound: DiscardedNorm,
}

impl PatchingReport {
    /// Records of the returned patches whose rank the cap set.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_partitionedtreetn::PatchingReport;
    ///
    /// let report = PatchingReport::default();
    /// assert_eq!(report.truncated_by_cap().count(), 0);
    /// ```
    pub fn truncated_by_cap(&self) -> impl Iterator<Item = &PatchCapRecord> {
        self.patches.iter().filter(|record| record.cap_truncated)
    }

    /// Frobenius norm of the input covered by the reported stages.
    ///
    /// Zero for an empty report.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_partitionedtreetn::PatchingReport;
    ///
    /// assert_eq!(PatchingReport::default().input_norm(), 0.0);
    /// ```
    #[must_use]
    pub fn input_norm(&self) -> f64 {
        self.input_norm
    }

    /// Combined Frobenius norm bound discarded by the reported truncations and
    /// dropped patches.
    ///
    /// For [`add_with_patching_with_report`](super::add_with_patching_with_report)
    /// this bounds the Frobenius distance from the exact combined input patches
    /// to the returned partition (up to rounding). For
    /// [`contract_adaptive_with_report`](super::contract_adaptive_with_report)
    /// it covers only post-sum group truncations, the closing truncation, and
    /// dropped patches, not pairwise contraction or operand projection error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::DiscardedNorm;
    /// use tensor4all_partitionedtreetn::PatchingReport;
    ///
    /// assert_eq!(PatchingReport::default().error_bound(), DiscardedNorm::default());
    /// ```
    #[must_use]
    pub fn error_bound(&self) -> DiscardedNorm {
        self.error_bound
    }

    /// [`Self::error_bound`] divided by [`Self::input_norm`].
    ///
    /// Zero when nothing was discarded, including when [`Self::input_norm`] is
    /// zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::DiscardedNorm;
    /// use tensor4all_partitionedtreetn::PatchingReport;
    ///
    /// assert_eq!(
    ///     PatchingReport::default().relative_error_bound(),
    ///     DiscardedNorm::default()
    /// );
    /// ```
    #[must_use]
    pub fn relative_error_bound(&self) -> DiscardedNorm {
        self.error_bound.relative_to(self.input_norm)
    }
}

#[derive(Debug)]
struct SplitNode {
    projection_error: f64,
    projection_input_norm: Option<f64>,
    kind: SplitNodeKind,
}

#[derive(Debug)]
enum SplitNodeKind {
    Pending,
    Leaf(Projector),
    Split(Vec<usize>),
}

/// Tree of `add_with_patching` splits, used only when reporting, so
/// `project_if_present` round-off compressions combine by orthogonality across
/// disjoint children and by the triangle inequality along ancestor edges.
#[derive(Debug, Default)]
pub(super) struct SplitTree {
    nodes: Vec<SplitNode>,
    roots: Vec<usize>,
}

impl SplitTree {
    pub(super) fn add_root(&mut self) -> usize {
        let id = self.nodes.len();
        self.nodes.push(SplitNode {
            projection_error: 0.0,
            projection_input_norm: None,
            kind: SplitNodeKind::Pending,
        });
        self.roots.push(id);
        id
    }

    pub(super) fn add_child(
        &mut self,
        parent: usize,
        projection_error: f64,
        projection_input_norm: Option<f64>,
    ) -> usize {
        let id = self.nodes.len();
        self.nodes.push(SplitNode {
            projection_error,
            projection_input_norm,
            kind: SplitNodeKind::Pending,
        });
        if let Some(node) = self.nodes.get_mut(parent) {
            match &mut node.kind {
                SplitNodeKind::Split(children) => children.push(id),
                _ => node.kind = SplitNodeKind::Split(vec![id]),
            }
        }
        id
    }

    pub(super) fn set_leaf(&mut self, id: usize, projector: Projector) {
        if let Some(node) = self.nodes.get_mut(id) {
            node.kind = SplitNodeKind::Leaf(projector);
        }
    }

    fn eval_node(
        &self,
        id: usize,
        leaves: &FxHashMap<&Projector, (f64, DiscardedNorm)>,
    ) -> (f64, DiscardedNorm) {
        let Some(node) = self.nodes.get(id) else {
            return (0.0, DiscardedNorm::default());
        };
        let (inner_norm, mut bound) = match &node.kind {
            SplitNodeKind::Pending => (0.0, DiscardedNorm::default()),
            SplitNodeKind::Leaf(projector) => leaves
                .get(projector)
                .copied()
                .unwrap_or((0.0, DiscardedNorm::default())),
            SplitNodeKind::Split(children) => {
                let mut norm = 0.0_f64;
                let mut total = 0.0_f64;
                let mut by_cap = 0.0_f64;
                for &child in children {
                    let (child_norm, child_bound) = self.eval_node(child, leaves);
                    norm = norm.hypot(child_norm);
                    total = total.hypot(child_bound.total);
                    by_cap = by_cap.hypot(child_bound.by_max_bond_dim);
                }
                (
                    norm,
                    DiscardedNorm {
                        total,
                        by_max_bond_dim: by_cap,
                    },
                )
            }
        };
        bound.total += node.projection_error;
        let norm = node.projection_input_norm.unwrap_or(inner_norm);
        (norm, bound)
    }

    fn evaluate(
        &self,
        leaves: &FxHashMap<&Projector, (f64, DiscardedNorm)>,
    ) -> (f64, DiscardedNorm) {
        let mut norm = 0.0_f64;
        let mut total = 0.0_f64;
        let mut by_cap = 0.0_f64;
        for &root in &self.roots {
            let (root_norm, root_bound) = self.eval_node(root, leaves);
            norm = norm.hypot(root_norm);
            total = total.hypot(root_bound.total);
            by_cap = by_cap.hypot(root_bound.by_max_bond_dim);
        }
        (
            norm,
            DiscardedNorm {
                total,
                by_max_bond_dim: by_cap,
            },
        )
    }
}

/// Sink collected during one `_with_report` call.
///
/// The plain entry points pass `None` and never allocate one.
#[derive(Debug)]
pub(super) struct ReportSink<V> {
    pub(super) records: Vec<(PatchOrderKey<V>, PatchCapRecord)>,
    pub(super) dropped: Vec<(PatchOrderKey<V>, (Projector, f64))>,
    pub(super) group_truncations: FxHashMap<Projector, (DiscardedNorm, Option<f64>)>,
    pub(super) split_tree: SplitTree,
}

impl<V> Default for ReportSink<V> {
    fn default() -> Self {
        Self {
            records: Vec::new(),
            dropped: Vec::new(),
            group_truncations: FxHashMap::default(),
            split_tree: SplitTree::default(),
        }
    }
}

impl<V: Ord> ReportSink<V> {
    /// Finalize a report for `add_with_patching_with_report`, folding in the
    /// split-tree projection compressions.
    pub(super) fn finish_add(mut self) -> PatchingReport {
        self.records.sort_by(|left, right| left.0.cmp(&right.0));
        self.dropped.sort_by(|left, right| left.0.cmp(&right.0));

        let mut leaves: FxHashMap<&Projector, (f64, DiscardedNorm)> =
            FxHashMap::with_capacity_and_hasher(
                self.records.len() + self.dropped.len(),
                Default::default(),
            );
        for (_, record) in &self.records {
            leaves.insert(
                &record.projector,
                (record.input_norm, record.discarded_norm),
            );
        }
        for (_, (projector, norm)) in &self.dropped {
            leaves.insert(
                projector,
                (
                    *norm,
                    DiscardedNorm {
                        total: *norm,
                        by_max_bond_dim: 0.0,
                    },
                ),
            );
        }
        let (input_norm, error_bound) = self.split_tree.evaluate(&leaves);
        PatchingReport {
            patches: self.records.into_iter().map(|(_, record)| record).collect(),
            dropped_patches: self.dropped.into_iter().map(|(_, entry)| entry).collect(),
            input_norm,
            error_bound,
        }
    }

    /// Finalize a report for `contract_adaptive_with_report`, combining each
    /// retained or dropped patch with its post-sum group truncation bound.
    pub(super) fn finish_contract(mut self) -> PatchingReport {
        let mut group_truncations = self.group_truncations;
        for (_, record) in &mut self.records {
            if let Some((group_bound, group_input_norm)) =
                group_truncations.remove(&record.projector)
            {
                record.discarded_norm.total += group_bound.total;
                record.discarded_norm.by_max_bond_dim += group_bound.by_max_bond_dim;
                if let Some(norm) = group_input_norm {
                    record.input_norm = norm;
                }
            }
        }
        self.records.sort_by(|left, right| left.0.cmp(&right.0));
        self.dropped.sort_by(|left, right| left.0.cmp(&right.0));

        enum PatchItem<'a> {
            Retained(&'a PatchCapRecord),
            Dropped(&'a (Projector, f64)),
        }
        let mut items: Vec<(&PatchOrderKey<V>, PatchItem<'_>)> =
            Vec::with_capacity(self.records.len() + self.dropped.len());
        for (key, record) in &self.records {
            items.push((key, PatchItem::Retained(record)));
        }
        for (key, dropped) in &self.dropped {
            items.push((key, PatchItem::Dropped(dropped)));
        }
        items.sort_by(|left, right| left.0.cmp(right.0));

        let mut input_norm = 0.0_f64;
        let mut total = 0.0_f64;
        let mut by_cap = 0.0_f64;
        let mut dropped_patches = Vec::with_capacity(self.dropped.len());
        for (_, item) in items {
            match item {
                PatchItem::Retained(record) => {
                    input_norm = input_norm.hypot(record.input_norm);
                    total = total.hypot(record.discarded_norm.total);
                    by_cap = by_cap.hypot(record.discarded_norm.by_max_bond_dim);
                }
                PatchItem::Dropped((projector, closing_norm)) => {
                    let (dropped_bound, patch_norm) = match group_truncations.remove(projector) {
                        Some((group_bound, group_input_norm)) => {
                            by_cap = by_cap.hypot(group_bound.by_max_bond_dim);
                            (
                                group_bound.total + closing_norm,
                                group_input_norm.unwrap_or(*closing_norm),
                            )
                        }
                        None => (*closing_norm, *closing_norm),
                    };
                    input_norm = input_norm.hypot(patch_norm);
                    total = total.hypot(dropped_bound);
                    dropped_patches.push((projector.clone(), dropped_bound));
                }
            }
        }
        PatchingReport {
            patches: self.records.into_iter().map(|(_, record)| record).collect(),
            dropped_patches,
            input_norm,
            error_bound: DiscardedNorm {
                total,
                by_max_bond_dim: by_cap,
            },
        }
    }
}

/// Record one truncated patch, whether the cap set one of its ranks, and its
/// discarded norm bound.
pub(super) fn record_patch<V>(
    patch: &SubDomainTreeTN<V>,
    cap_truncated: bool,
    input_norm: f64,
    discarded_norm: DiscardedNorm,
) -> (PatchOrderKey<V>, PatchCapRecord)
where
    V: Clone + std::hash::Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut bond_dims = patch.data().link_dims();
    bond_dims.sort_unstable();
    (
        patch.patch_order_key().clone(),
        PatchCapRecord {
            projector: patch.projector().clone(),
            bond_dims,
            cap_truncated,
            input_norm,
            discarded_norm,
        },
    )
}

/// Record one patch dropped by the `BudgetAllocation::Volume` budget.
pub(super) fn record_dropped_patch<V>(
    patch: &SubDomainTreeTN<V>,
    norm: f64,
) -> (PatchOrderKey<V>, (Projector, f64))
where
    V: Clone + std::hash::Hash + Eq + Ord + Send + Sync + Debug,
{
    (
        patch.patch_order_key().clone(),
        (patch.projector().clone(), norm),
    )
}
