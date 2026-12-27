//! Per-patch and grouped patch mapping of one partition, and per-patch mapping
//! of several partitions, on caller-owned scheduler lanes (#1495, #1498,
//! #1736).

use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;

use hataori::{map_in_lanes, MapInError};
use hataori_tenferro::TenferroLanes;
use tensor4all_core::{AnyScalar, DynIndex};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::TruncationOptions;

use crate::error::{PartitionedTreeTNError, Result};
use crate::lpt::{reorder_for_lpt, restore_canonical_order, WorkCost};
use crate::partitioned_tree_tn::groups::GroupOutputCollector;
use crate::partitioned_tree_tn::{
    ensure_center, ensure_no_derived_regions, validate_truncation_options, PartitionedTreeTN,
};
use crate::projector::Projector;
use crate::subdomain_tree_tn::{ScalarKind, SubDomainTreeTN};

/// Where the per-item work of a partitioned operation runs: spread over
/// caller-owned scheduler lanes, or one item after another on one
/// caller-held [`Session`].
///
/// The `_on_lanes` and `_on_session` forms of an operation share one body
/// written against this runner, so both forms produce the same patches.
pub(crate) enum PatchRunner<'r, 's> {
    /// One explicit [`Session`] per lane item, on the caller's lanes.
    Lanes(&'r mut TenferroLanes),
    /// Every item on this session, in input order.
    Session(&'r mut Session<'s>),
}

impl PatchRunner<'_, '_> {
    /// Number of items that can run at once (1 for a session).
    pub(crate) fn lane_count(&self) -> usize {
        match self {
            Self::Lanes(lanes) => lanes.lane_count(),
            Self::Session(_) => 1,
        }
    }

    /// Run `f` on every item, handing it an explicit [`Session`], and return
    /// the outputs in input item order. Only an executor failure is an `Err`.
    pub(crate) fn map_items<Item, Out, F>(&mut self, items: Vec<Item>, f: F) -> Result<Vec<Out>>
    where
        Item: Send,
        Out: Send,
        F: Fn(Item, &mut Session<'_>) -> Out + Sync,
    {
        match self {
            Self::Session(session) => Ok(items.into_iter().map(|item| f(item, session)).collect()),
            Self::Lanes(lanes) => {
                let outcome = map_in_lanes(&mut **lanes, items, |item, lane| {
                    tensor4all_tensorbackend::with_lane_scope(|| {
                        let mut session = Session::new(lane);
                        Ok::<_, String>(f(item, &mut session))
                    })
                });
                match outcome {
                    Ok(results) => Ok(results),
                    Err(MapInError::Callback(error)) => Err(PartitionedTreeTNError::LaneFanOut {
                        message: format!("a lane callback failed unexpectedly: {error}"),
                    }),
                    Err(error) => Err(PartitionedTreeTNError::LaneFanOut {
                        message: format!("the lane executor failed: {error}"),
                    }),
                }
            }
        }
    }

    /// [`Self::map_items`] for fallible items: callback errors are returned
    /// as data, never short-circuited, so callers can apply the shared "first
    /// fault in group order wins" rule (see `GroupOutputCollector`) over
    /// callback results and output validation together.
    pub(crate) fn run<Item, Out, F>(&mut self, items: Vec<Item>, f: F) -> Result<Vec<Result<Out>>>
    where
        Item: Send,
        Out: Send,
        F: Fn(Item, &mut Session<'_>) -> Result<Out> + Sync,
    {
        self.map_items(items, f)
    }

    /// [`Self::run`] in longest-processing-time-first (LPT) order when more
    /// than one item can run at once, returning every item's result in the
    /// original canonical input order.
    pub(crate) fn run_lpt<Item, Out, CostFn, F>(
        &mut self,
        items: Vec<Item>,
        cost_fn: CostFn,
        f: F,
    ) -> Result<Vec<Result<Out>>>
    where
        Item: Send,
        Out: Send,
        CostFn: FnMut(&Item) -> WorkCost,
        F: Fn(Item, &mut Session<'_>) -> Result<Out> + Sync,
    {
        let (dispatch_items, order) = reorder_for_lpt(self.lane_count(), items, cost_fn);
        let results = self.run(dispatch_items, f)?;
        restore_canonical_order(order, results)
    }
}

/// Distribute `items` over `lanes` in LPT order ([`PatchRunner::run_lpt`] on
/// lanes).
pub(crate) fn run_in_lanes_lpt<Item, Out, CostFn, F>(
    lanes: &mut TenferroLanes,
    items: Vec<Item>,
    cost_fn: CostFn,
    f: F,
) -> Result<Vec<Result<Out>>>
where
    Item: Send,
    Out: Send,
    CostFn: FnMut(&Item) -> WorkCost,
    F: Fn(Item, &mut Session<'_>) -> Result<Out> + Sync,
{
    PatchRunner::Lanes(lanes).run_lpt(items, cost_fn, f)
}

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Apply `f` to every patch on caller-owned scheduler lanes and collect
    /// the results into a validated partition.
    ///
    /// This is the lanes counterpart of [`Self::try_map_patches`]: patches are
    /// ordered deterministically by [`Self::iter`], distributed over `lanes`
    /// with one explicit [`Session`] per lane item (with no `lanes.len() == 1`
    /// special case), and reassembled in canonical order so results are
    /// bit-identical across lane counts.
    ///
    /// The callback `f` receives each patch and the lane's explicit
    /// [`Session`], and may change the patch's tensor network, site indices,
    /// and projector provided all returned patches share one named topology,
    /// site-index placement, and scalar dtype, and have pairwise disjoint
    /// projectors. The collected patches are validated through
    /// [`Self::from_subdomains`], except that two patches with equal projectors
    /// are refused, not replaced.
    ///
    /// When [`Self::coverage`] is `Some(cov)` and `cov` remains valid on the
    /// mapped site space, `cov` is preserved and every output projector must
    /// lie inside `cov`; any output projector reaching outside `cov` returns
    /// [`PartitionedTreeTNError::OutsideCoverage`]. If `f` removes or changes
    /// a site index referenced by `cov` so `cov` cannot be transported, returns
    /// [`PartitionedTreeTNError::CoverageSiteSpaceChanged`]; call
    /// [`Self::clear_coverage`] first to opt out, then re-attach one with
    /// [`Self::with_coverage`].
    /// On any error, `self` is left untouched.
    ///
    /// # Arguments
    ///
    /// * `f` - Per-patch mapping callback taking a patch and the lane's
    ///   explicit [`Session`].
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when a derived region cannot be preserved after mapping.
    ///
    /// Returns the first error raised by `f` in canonical [`Self::iter`]
    /// order, [`PartitionedTreeTNError::LaneFanOut`] when the lane executor
    /// fails, [`PartitionedTreeTNError::OverlappingProjectors`] if two returned
    /// patches have equal or overlapping projectors,
    /// [`PartitionedTreeTNError::OutsideCoverage`] if `self.coverage()` is
    /// `Some(cov)` on a compatible site space and a returned patch's projector
    /// reaches outside `cov`, or the first validation error from
    /// [`Self::from_subdomains`]:
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`], or a patch validation error.
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let k = DynIndex::new_dyn(2);
    /// let a = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![k.clone(), bond.clone()], vec![1.0_f64, 2.0, 3.0, 5.0])?,
    ///         IdxTensor::from_dense(vec![bond, a], vec![1.0_f64, 0.0, 0.0, 1.0])?,
    ///     ],
    ///     vec![0usize, 1],
    /// )?;
    /// let p0 = Projector::from_pairs([(k.clone(), 0)])?;
    /// let p1 = Projector::from_pairs([(k, 1)])?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), p0.clone())?,
    ///     SubDomainTreeTN::new(tree, p1.clone())?,
    /// ])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    /// let opts = TruncationOptions::default().with_max_bond_dim(1);
    ///
    /// let mapped = partition.try_map_patches_on_lanes(
    ///     |patch, session| {
    ///         let mut out = patch.clone();
    ///         out.truncate_on_session(&0, opts, session)?;
    ///         Ok(out)
    ///     },
    ///     &mut lanes,
    /// )?;
    ///
    /// assert_eq!(mapped.len(), 2);
    /// assert_eq!(mapped.get(&p0).ok_or("missing p0")?.data().link_dims(), vec![1]);
    /// assert_eq!(mapped.get(&p1).ok_or("missing p1")?.data().link_dims(), vec![1]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_map_patches_on_lanes<F>(&self, f: F, lanes: &mut TenferroLanes) -> Result<Self>
    where
        F: Fn(&SubDomainTreeTN<V>, &mut Session<'_>) -> Result<SubDomainTreeTN<V>> + Sync,
    {
        self.try_map_patches_with(f, &mut PatchRunner::Lanes(lanes))
    }

    /// Apply `f` to every patch, one after another on the caller's `session`,
    /// and collect the results into a validated partition.
    ///
    /// This is the session counterpart of [`Self::try_map_patches_on_lanes`],
    /// for a caller that already holds a [`Session`] (for example inside a
    /// lane item of [`Self::try_map_patch_groups_on_lanes`]) and must not
    /// enter the process-global backend. `f` is handed the same `session` for
    /// every patch. The result equals that of [`Self::try_map_patches`] and
    /// [`Self::try_map_patches_on_lanes`] for the same `f`.
    ///
    /// # Arguments
    ///
    /// * `f` - Per-patch mapping callback taking a patch and `session`.
    /// * `session` - Explicit session every patch runs on.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::try_map_patches_on_lanes`] except
    /// [`PartitionedTreeTNError::LaneFanOut`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_tensorbackend::explicit::Session;
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let k = DynIndex::new_dyn(2);
    /// let a = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![k.clone(), bond.clone()], vec![1.0_f64, 2.0, 3.0, 5.0])?,
    ///         IdxTensor::from_dense(vec![bond, a], vec![1.0_f64, 0.0, 0.0, 1.0])?,
    ///     ],
    ///     vec![0usize, 1],
    /// )?;
    /// let p0 = Projector::from_pairs([(k.clone(), 0)])?;
    /// let p1 = Projector::from_pairs([(k, 1)])?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), p0.clone())?,
    ///     SubDomainTreeTN::new(tree, p1.clone())?,
    /// ])?;
    /// let mut engine = CpuEngine::serial();
    /// let mut session = Session::new(&mut engine);
    /// let opts = TruncationOptions::default().with_max_bond_dim(1);
    ///
    /// let mapped = partition.try_map_patches_on_session(
    ///     |patch, session| {
    ///         let mut out = patch.clone();
    ///         out.truncate_on_session(&0, opts, session)?;
    ///         Ok(out)
    ///     },
    ///     &mut session,
    /// )?;
    ///
    /// assert_eq!(mapped.len(), 2);
    /// assert_eq!(mapped.get(&p0).ok_or("missing p0")?.data().link_dims(), vec![1]);
    /// assert_eq!(mapped.get(&p1).ok_or("missing p1")?.data().link_dims(), vec![1]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_map_patches_on_session<F>(&self, f: F, session: &mut Session<'_>) -> Result<Self>
    where
        F: Fn(&SubDomainTreeTN<V>, &mut Session<'_>) -> Result<SubDomainTreeTN<V>> + Sync,
    {
        self.try_map_patches_with(f, &mut PatchRunner::Session(session))
    }

    fn try_map_patches_with<F>(&self, f: F, runner: &mut PatchRunner<'_, '_>) -> Result<Self>
    where
        F: Fn(&SubDomainTreeTN<V>, &mut Session<'_>) -> Result<SubDomainTreeTN<V>> + Sync,
    {
        let patches: Vec<&SubDomainTreeTN<V>> = self.values().collect();
        let mapped = runner
            .run_lpt(
                patches,
                |patch| WorkCost::of_subdomain(patch),
                |patch, session| f(patch, session),
            )?
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        self.collect_mapped_patches(mapped)
    }

    /// Apply `f` to every patch of several partitions in one dispatch on
    /// caller-owned scheduler lanes, and return one validated partition per
    /// input partition, in input order.
    ///
    /// Use this instead of one [`Self::try_map_patches_on_lanes`] call per
    /// partition when the partitions are independent: every patch of every
    /// partition is one lane item, so no partition waits for the slowest patch
    /// of the one before it. The outputs stay separate, so patches of different
    /// partitions may end on equal or overlapping projectors. Collected into one
    /// partition, a patch would replace an earlier one with an equal projector,
    /// and other overlaps would be refused (see [`Self::from_subdomains`]).
    ///
    /// Output `i` equals `partitions[i].try_map_patches_on_lanes(..)` with the
    /// same per-patch map, including its rules for [`Self::coverage`] and
    /// [`Self::derived_regions`], which apply to each partition on its own.
    /// Results are bit-identical across lane counts.
    ///
    /// # Arguments
    ///
    /// * `partitions` - Partitions to map. They may differ in topology, site
    ///   indices and dtype. An empty slice gives an empty vector, and a
    ///   partition without patches gives one without patches.
    /// * `f` - Per-patch mapping callback taking the position of the patch's
    ///   partition in `partitions`, the patch, and the lane's explicit
    ///   [`Session`]. The position lets one call apply a different map to each
    ///   partition, for example to the two operands of a contraction.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::LaneFanOut`] when the lane executor
    /// fails. Otherwise returns the first error in the order of `partitions`,
    /// where each partition reports the errors documented by
    /// [`Self::try_map_patches_on_lanes`]: an error raised by `f`, then a
    /// validation error of its mapped patches. On any error no partition is
    /// returned, and `partitions` is left untouched.
    ///
    /// # Examples
    ///
    /// Rename a different site of each partition to one common site. Both
    /// results then hold a patch on the same projector.
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorIndex};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let sources = [DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    /// let target = DynIndex::new_dyn(2);
    /// let on_coordinate_1 = |site: &DynIndex| Projector::from_pairs([(site.clone(), 1)]);
    /// let one_patch = |site: &DynIndex, value: f64| -> Result<_, Box<dyn std::error::Error>> {
    ///     let tensor = IdxTensor::from_dense(vec![site.clone()], vec![0.0, value])?;
    ///     let tree = TreeTN::from_tensors(vec![tensor], vec![0usize])?;
    ///     let patch = SubDomainTreeTN::new(tree, on_coordinate_1(site)?)?;
    ///     Ok(PartitionedTreeTN::from_subdomain(patch)?)
    /// };
    /// let partitions = [one_patch(&sources[0], 3.0)?, one_patch(&sources[1], 5.0)?];
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let renamed = PartitionedTreeTN::try_map_partitions_on_lanes(
    ///     &partitions,
    ///     |position, patch, session| {
    ///         let tree = patch.data().replaceind(&sources[position], &target)?;
    ///         SubDomainTreeTN::new_on_session(tree, on_coordinate_1(&target)?, session)
    ///     },
    ///     &mut lanes,
    /// )?;
    ///
    /// assert_eq!(renamed.len(), 2);
    /// for (partition, value) in renamed.iter().zip([3.0, 5.0]) {
    ///     assert!(partition.contains(&on_coordinate_1(&target)?));
    ///     let dense = partition.to_treetn()?.to_dense()?;
    ///     assert_eq!(dense.to_vec::<f64>()?, vec![0.0, value]);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_map_partitions_on_lanes<F>(
        partitions: &[Self],
        f: F,
        lanes: &mut TenferroLanes,
    ) -> Result<Vec<Self>>
    where
        F: Fn(usize, &SubDomainTreeTN<V>, &mut Session<'_>) -> Result<SubDomainTreeTN<V>> + Sync,
    {
        let items: Vec<(usize, &SubDomainTreeTN<V>)> = partitions
            .iter()
            .enumerate()
            .flat_map(|(position, partition)| {
                partition.values().map(move |patch| (position, patch))
            })
            .collect();
        let mut results = run_in_lanes_lpt(
            lanes,
            items,
            |(_, patch)| WorkCost::of_subdomain(patch),
            |(position, patch), session| f(position, patch, session),
        )?
        .into_iter();

        // Finishing one partition before looking at the next keeps the first
        // fault that one call per partition would report.
        partitions
            .iter()
            .map(|partition| {
                let mapped = results
                    .by_ref()
                    .take(partition.len())
                    .collect::<Result<Vec<_>>>()?;
                partition.collect_mapped_patches(mapped)
            })
            .collect()
    }

    /// Conjugate every patch tensor on caller-owned scheduler lanes, preserving
    /// projectors and compatible coverage.
    ///
    /// This is the lanes counterpart of [`Self::conj`]: patches are distributed
    /// over `lanes` via [`Self::try_map_patches_on_lanes`] in canonical
    /// [`Self::iter`] order, conjugating each tensor with
    /// [`tensor4all_core::conj_on_session`] and rebuilding each patch with
    /// [`SubDomainTreeTN::new_on_session`] without entering the process-global
    /// backend. Results are bit-identical across lane counts and match
    /// [`Self::conj`].
    ///
    /// An empty partition returns an empty partition with [`Self::coverage`]
    /// preserved identically to [`Self::conj`].
    ///
    /// # Arguments
    ///
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when an
    /// implicit-identity patch carries a non-admitted explicit tensor.
    ///
    /// Returns the first error in canonical [`Self::iter`] order when
    /// conjugating a tensor or rebuilding a patch fails,
    /// [`PartitionedTreeTNError::LaneFanOut`] when the lane executor fails, or
    /// the validation errors documented by [`Self::try_map_patches_on_lanes`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use num_complex::Complex64;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![site.clone()],
    ///         vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), 1)])?)?,
    /// ])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let conj = partition.conj_on_lanes(&mut lanes)?;
    /// let dense = conj.to_treetn()?.to_dense()?;
    /// assert_eq!(
    ///     dense.to_vec::<Complex64>()?,
    ///     vec![Complex64::new(1.0, -2.0), Complex64::new(3.0, 4.0)]
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn conj_on_lanes(&self, lanes: &mut TenferroLanes) -> Result<Self> {
        self.try_map_patches_on_lanes(
            |patch, session| conj_patch_on_session(patch, session, "conj_on_lanes"),
            lanes,
        )
    }

    /// Conjugate every patch tensor, one patch after another on the caller's
    /// `session`, preserving projectors and compatible coverage.
    ///
    /// This is the session counterpart of [`Self::conj_on_lanes`]: patches run
    /// one after another on `session` via [`Self::try_map_patches_on_session`]
    /// in canonical [`Self::iter`] order, conjugating each tensor with
    /// [`tensor4all_core::conj_on_session`] and rebuilding each patch with
    /// [`SubDomainTreeTN::new_on_session`] without entering the process-global
    /// backend, so a lane item can run it on the [`Session`] it was handed.
    /// The result matches [`Self::conj`].
    ///
    /// An empty partition returns an empty partition with [`Self::coverage`]
    /// preserved identically to [`Self::conj`].
    ///
    /// # Arguments
    ///
    /// * `session` - Explicit session every patch runs on.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when an
    /// implicit-identity patch carries a non-admitted explicit tensor.
    ///
    /// Returns the first error in canonical [`Self::iter`] order when
    /// conjugating a tensor or rebuilding a patch fails, or the validation
    /// errors documented by [`Self::try_map_patches_on_session`].
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_tensorbackend::explicit::Session;
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![site.clone()],
    ///         vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), 1)])?)?,
    /// ])?;
    /// let mut engine = CpuEngine::serial();
    /// let mut session = Session::new(&mut engine);
    ///
    /// let conj = partition.conj_on_session(&mut session)?;
    /// let dense = conj.to_treetn()?.to_dense()?;
    /// assert_eq!(
    ///     dense.to_vec::<Complex64>()?,
    ///     vec![Complex64::new(1.0, -2.0), Complex64::new(3.0, 4.0)]
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn conj_on_session(&self, session: &mut Session<'_>) -> Result<Self> {
        self.try_map_patches_on_session(
            |patch, session| conj_patch_on_session(patch, session, "conj_on_session"),
            session,
        )
    }

    /// Return the elementwise real part of every patch on caller-owned
    /// scheduler lanes without materializing the dense tensor, preserving
    /// coverage and patch keys.
    ///
    /// Results are bit-identical across lane counts. For a real-storage
    /// partition, returns a clone directly without forming a direct sum. For a
    /// complex-storage partition, conjugates on `lanes` and calls
    /// [`Self::axpby_truncated_on_lanes`].
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::Empty`] if `self` has no patches,
    /// [`PartitionedTreeTNError::InvalidOptions`] if `options` is
    /// invalid, [`PartitionedTreeTNError::DerivedRegion`] when a derived region
    /// is present, [`PartitionedTreeTNError::InvalidCenter`] if `center` is not a
    /// node of the partition's topology, or any error from
    /// [`Self::conj_on_lanes`] or [`Self::axpby_truncated_on_lanes`] (lanes
    /// methods require dense storage and refuse structured/diagonal payloads).
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use num_complex::Complex64;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![site.clone()],
    ///         vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), 1)])?)?,
    /// ])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let re = partition.real_part_on_lanes(&0usize, TruncationOptions::default(), &mut lanes)?;
    /// let vals = re.to_treetn()?.to_dense()?.to_vec::<Complex64>()?;
    /// assert!((vals[0] - Complex64::new(1.0, 0.0)).norm() < 1e-12);
    /// assert!((vals[1] - Complex64::new(3.0, 0.0)).norm() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn real_part_on_lanes(
        &self,
        center: &V,
        options: TruncationOptions,
        lanes: &mut TenferroLanes,
    ) -> Result<Self> {
        validate_truncation_options(&options)?;
        self.validate_contents()?;
        ensure_no_derived_regions(self.derived_regions())?;
        let template = self
            .data
            .values()
            .next()
            .ok_or(PartitionedTreeTNError::Empty)?;
        ensure_center(template.data(), center)?;
        if matches!(
            template.scalar_kind()?,
            Some(ScalarKind::F32 | ScalarKind::F64)
        ) {
            return Ok(self.clone());
        }
        let conj = self.conj_on_lanes(lanes)?;
        self.axpby_truncated_on_lanes(
            AnyScalar::new_real(0.5),
            &conj,
            AnyScalar::new_real(0.5),
            center,
            options,
            None,
            lanes,
        )
    }

    /// Return the elementwise imaginary part of every patch on caller-owned
    /// scheduler lanes without materializing the dense tensor, preserving
    /// coverage and patch keys.
    ///
    /// Results are bit-identical across lane counts. For a real-storage
    /// partition, returns an exact zero partition with the same coverage,
    /// patch keys, and real dtype without forming a direct sum (requires finite
    /// entries: scaling by `0.0` turns non-finite entries into `NaN`). For a
    /// complex-storage partition, conjugates on `lanes` and calls
    /// [`Self::axpby_truncated_on_lanes`].
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::Empty`] if `self` has no patches,
    /// [`PartitionedTreeTNError::InvalidOptions`] if `options` is
    /// invalid, [`PartitionedTreeTNError::DerivedRegion`] when a derived region
    /// is present, [`PartitionedTreeTNError::InvalidCenter`] if `center` is not a
    /// node of the partition's topology, or any error from
    /// [`Self::scale_on_lanes`], [`Self::conj_on_lanes`], or
    /// [`Self::axpby_truncated_on_lanes`] (lanes methods require dense storage
    /// and refuse structured/diagonal payloads).
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use num_complex::Complex64;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![site.clone()],
    ///         vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), 1)])?)?,
    /// ])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let im = partition.imag_part_on_lanes(&0usize, TruncationOptions::default(), &mut lanes)?;
    /// let vals = im.to_treetn()?.to_dense()?.to_vec::<Complex64>()?;
    /// assert!((vals[0] - Complex64::new(2.0, 0.0)).norm() < 1e-12);
    /// assert!((vals[1] - Complex64::new(-4.0, 0.0)).norm() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn imag_part_on_lanes(
        &self,
        center: &V,
        options: TruncationOptions,
        lanes: &mut TenferroLanes,
    ) -> Result<Self> {
        validate_truncation_options(&options)?;
        self.validate_contents()?;
        ensure_no_derived_regions(self.derived_regions())?;
        let template = self
            .data
            .values()
            .next()
            .ok_or(PartitionedTreeTNError::Empty)?;
        ensure_center(template.data(), center)?;
        if matches!(
            template.scalar_kind()?,
            Some(ScalarKind::F32 | ScalarKind::F64)
        ) {
            return self.scale_on_lanes(AnyScalar::new_real(0.0), lanes);
        }
        let conj = self.conj_on_lanes(lanes)?;
        self.axpby_truncated_on_lanes(
            AnyScalar::new_complex(0.0, -0.5),
            &conj,
            AnyScalar::new_complex(0.0, 0.5),
            center,
            options,
            None,
            lanes,
        )
    }

    /// Group patches that agree on the projected values of `group_by`, apply
    /// `f` once per group on caller-owned scheduler lanes, and collect all
    /// returned patches into a validated partition.
    ///
    /// This is the lanes counterpart of [`Self::try_map_patch_groups`]: for
    /// each patch in `self`, its group key is the restriction of its projector
    /// to the indices in `group_by` that it projects. Groups are ordered in
    /// deterministic ascending [`Projector`] order, and the patches within
    /// each group keep their deterministic [`Self::iter`] order, independent
    /// of insertion order. Each group forms one lane item that runs
    /// sequentially on one lane with an explicit [`Session`], with no
    /// `lanes.len() == 1` special case, so results are bit-identical across
    /// lane counts.
    ///
    /// When `group_by` is empty and `self` is non-empty, every patch falls into
    /// one group with an empty [`Projector`] in [`Self::iter`] order. When
    /// `self` is empty, `f` is not called and an empty partition is returned.
    ///
    /// For each group, `f` receives the group's shared projector, the slice of
    /// patches in that group, and the lane's explicit [`Session`], and may
    /// return any number of patches (zero to drop the group, one to merge the
    /// group, or several). Every returned patch must agree with the group's
    /// projector on every index in `group_by`; it is never silently re-keyed.
    /// All returned patches across all groups must have distinct, pairwise
    /// disjoint projectors and share one named topology, site-index placement,
    /// and scalar dtype, validated through [`Self::from_subdomains`].
    ///
    /// When [`Self::coverage`] is `Some(cov)` and `cov` remains valid on the
    /// mapped site space, `cov` is preserved and every output projector must
    /// lie inside `cov`; any output projector reaching outside `cov` returns
    /// [`PartitionedTreeTNError::OutsideCoverage`]. If `f` removes or changes
    /// a site index referenced by `cov` so `cov` cannot be transported, returns
    /// [`PartitionedTreeTNError::CoverageSiteSpaceChanged`]; call
    /// [`Self::clear_coverage`] first to opt out, then re-attach one with
    /// [`Self::with_coverage`].
    /// On any error, `self` is left untouched.
    ///
    /// # Arguments
    ///
    /// * `group_by` - Projected site indices whose coordinates define each
    ///   group.
    /// * `f` - Per-group callback taking the group's shared projector, the
    ///   group's patches in canonical [`Self::iter`] order, and the lane's
    ///   explicit [`Session`].
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when `self` carries derived regions.
    ///
    /// Returns the first error raised by `f` in canonical group order,
    /// [`PartitionedTreeTNError::LaneFanOut`] when the lane executor fails,
    /// [`PartitionedTreeTNError::ProjectorMismatch`] if a returned patch's
    /// projector disagrees with its group's projector on any index in
    /// `group_by`, [`PartitionedTreeTNError::OverlappingProjectors`] if two
    /// returned patches have equal or overlapping projectors,
    /// [`PartitionedTreeTNError::OutsideCoverage`] if `self.coverage()` is
    /// `Some(cov)` on a compatible site space and a returned patch's projector
    /// reaches outside `cov`, or the first validation error from
    /// [`Self::from_subdomains`]:
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`], or a patch validation error.
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{
    ///     PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
    /// };
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let site_g = DynIndex::new_dyn(2);
    /// let site_s = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(1);
    /// let tree = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![site_g.clone(), bond.clone()], vec![1.0_f64, 2.0])?,
    ///         IdxTensor::from_dense(vec![bond, site_s.clone()], vec![3.0_f64, 4.0])?,
    ///     ],
    ///     vec![0usize, 1usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(
    ///         tree.clone(),
    ///         Projector::from_pairs([(site_g.clone(), 0), (site_s.clone(), 0)])?,
    ///     )?,
    ///     SubDomainTreeTN::new(
    ///         tree.clone(),
    ///         Projector::from_pairs([(site_g.clone(), 0), (site_s.clone(), 1)])?,
    ///     )?,
    ///     SubDomainTreeTN::new(
    ///         tree,
    ///         Projector::from_pairs([(site_g.clone(), 1), (site_s.clone(), 0)])?,
    ///     )?,
    /// ])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    /// let opts = TruncationOptions::default().with_max_bond_dim(1);
    ///
    /// let merged = partition.try_map_patch_groups_on_lanes(
    ///     std::slice::from_ref(&site_g),
    ///     |group_proj, group, session| {
    ///         let mut sum = group[0].data().clone();
    ///         for patch in &group[1..] {
    ///             sum = sum
    ///                 .add(patch.data())
    ///                 .map_err(PartitionedTreeTNError::from)?;
    ///         }
    ///         let mut out = SubDomainTreeTN::new_on_session(sum, group_proj.clone(), session)?;
    ///         out.truncate_on_session(&0, opts, session)?;
    ///         Ok(vec![out])
    ///     },
    ///     &mut lanes,
    /// )?;
    ///
    /// assert_eq!(merged.len(), 2);
    /// assert!(merged.contains(&Projector::from_pairs([(site_g.clone(), 0)])?));
    /// assert!(merged.contains(&Projector::from_pairs([(site_g, 1)])?));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_map_patch_groups_on_lanes<F>(
        &self,
        group_by: &[DynIndex],
        f: F,
        lanes: &mut TenferroLanes,
    ) -> Result<Self>
    where
        F: Fn(
                &Projector,
                &[&SubDomainTreeTN<V>],
                &mut Session<'_>,
            ) -> Result<Vec<SubDomainTreeTN<V>>>
            + Sync,
    {
        self.try_map_patch_groups_with(group_by, f, &mut PatchRunner::Lanes(lanes))
    }

    /// Group patches by their projected values on `group_by` and map each
    /// group with `f`, one group after another on the caller's `session`.
    ///
    /// This is the session counterpart of
    /// [`Self::try_map_patch_groups_on_lanes`]; `f` is handed the same
    /// `session` for every group, and the result equals that of
    /// [`Self::try_map_patch_groups`] for the same `f`.
    ///
    /// # Arguments
    ///
    /// * `group_by` - Projected site indices whose coordinates define each
    ///   group.
    /// * `f` - Per-group callback taking the group's shared projector, the
    ///   group's patches in canonical [`Self::iter`] order, and `session`.
    /// * `session` - Explicit session every group runs on.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::try_map_patch_groups_on_lanes`]
    /// except [`PartitionedTreeTNError::LaneFanOut`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{
    ///     PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
    /// };
    /// use tensor4all_tensorbackend::explicit::Session;
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site_g = DynIndex::new_dyn(2);
    /// let site_s = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(1);
    /// let tree = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![site_g.clone(), bond.clone()], vec![1.0_f64, 2.0])?,
    ///         IdxTensor::from_dense(vec![bond, site_s.clone()], vec![3.0_f64, 4.0])?,
    ///     ],
    ///     vec![0usize, 1usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(
    ///         tree.clone(),
    ///         Projector::from_pairs([(site_g.clone(), 0), (site_s.clone(), 0)])?,
    ///     )?,
    ///     SubDomainTreeTN::new(
    ///         tree.clone(),
    ///         Projector::from_pairs([(site_g.clone(), 0), (site_s.clone(), 1)])?,
    ///     )?,
    ///     SubDomainTreeTN::new(
    ///         tree,
    ///         Projector::from_pairs([(site_g.clone(), 1), (site_s.clone(), 0)])?,
    ///     )?,
    /// ])?;
    /// let mut engine = CpuEngine::serial();
    /// let mut session = Session::new(&mut engine);
    ///
    /// let merged = partition.try_map_patch_groups_on_session(
    ///     std::slice::from_ref(&site_g),
    ///     |group_proj, group, session| {
    ///         let mut sum = group[0].data().clone();
    ///         for patch in &group[1..] {
    ///             sum = sum
    ///                 .add(patch.data())
    ///                 .map_err(PartitionedTreeTNError::from)?;
    ///         }
    ///         Ok(vec![SubDomainTreeTN::new_on_session(sum, group_proj.clone(), session)?])
    ///     },
    ///     &mut session,
    /// )?;
    ///
    /// assert_eq!(merged.len(), 2);
    /// assert!(merged.contains(&Projector::from_pairs([(site_g.clone(), 0)])?));
    /// assert!(merged.contains(&Projector::from_pairs([(site_g, 1)])?));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_map_patch_groups_on_session<F>(
        &self,
        group_by: &[DynIndex],
        f: F,
        session: &mut Session<'_>,
    ) -> Result<Self>
    where
        F: Fn(
                &Projector,
                &[&SubDomainTreeTN<V>],
                &mut Session<'_>,
            ) -> Result<Vec<SubDomainTreeTN<V>>>
            + Sync,
    {
        self.try_map_patch_groups_with(group_by, f, &mut PatchRunner::Session(session))
    }

    fn try_map_patch_groups_with<F>(
        &self,
        group_by: &[DynIndex],
        f: F,
        runner: &mut PatchRunner<'_, '_>,
    ) -> Result<Self>
    where
        F: Fn(
                &Projector,
                &[&SubDomainTreeTN<V>],
                &mut Session<'_>,
            ) -> Result<Vec<SubDomainTreeTN<V>>>
            + Sync,
    {
        ensure_no_derived_regions(self.derived_regions())?;
        let mut groups: HashMap<Projector, Vec<&SubDomainTreeTN<V>>> = HashMap::new();
        for (projector, patch) in self.iter() {
            let group_key = projector.filter_indices(group_by);
            groups.entry(group_key).or_default().push(patch);
        }

        let mut ordered_groups: Vec<(Projector, Vec<&SubDomainTreeTN<V>>)> =
            groups.into_iter().collect();
        ordered_groups.sort_by(|(left, _), (right, _)| left.canonical_cmp(right));

        let group_projectors: Vec<Projector> = ordered_groups
            .iter()
            .map(|(proj, _)| proj.clone())
            .collect();
        let group_results = runner.run_lpt(
            ordered_groups,
            |(_, group_patches)| WorkCost::sum_subdomains(group_patches.iter().copied()),
            |(group_proj, group_patches), session| f(&group_proj, &group_patches, session),
        )?;

        // The first fault in group order wins: every group's callback result
        // and output validation go through the same collector as the serial
        // path, in group order, regardless of completion order.
        let mut collector = GroupOutputCollector::new(group_by);
        for (group_proj, result) in group_projectors.iter().zip(group_results) {
            collector.accept(group_proj, result?)?;
        }
        let mapped = collector.into_mapped();

        Self::from_subdomains(mapped)?.transport_coverage_strict(self.coverage())
    }
}

/// Conjugate one patch on an explicit `session`: implicit-identity patches go
/// through the shared private path, every other patch is conjugated tensor by
/// tensor with [`tensor4all_core::conj_on_session`] and rebuilt with
/// [`SubDomainTreeTN::new_on_session`]. Shared by [`PartitionedTreeTN::conj_on_lanes`]
/// and [`PartitionedTreeTN::conj_on_session`] so both forms produce the same
/// patches.
fn conj_patch_on_session<V>(
    patch: &SubDomainTreeTN<V>,
    session: &mut Session<'_>,
    operation: &'static str,
) -> Result<SubDomainTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if patch.has_implicit_identity_nodes() {
        return crate::subdomain_tree_tn::implicit_identity::conj_implicit_identity_patch(
            patch,
            Some(session),
            operation,
        );
    }
    let mut data = patch.data().clone();
    for node in data.node_indices() {
        if let Some(tensor) = data.tensor(node) {
            let conjugated = tensor4all_core::conj_on_session(session, tensor)?;
            data.replace_tensor(node, conjugated)?;
        }
    }
    SubDomainTreeTN::new_on_session(data, patch.projector().clone(), session)
}
